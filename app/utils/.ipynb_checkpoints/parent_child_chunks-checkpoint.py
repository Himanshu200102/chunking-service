"""
Parent-child chunking for Docling documents.
Sequence ID pattern: Parents at 10000, 20000, 30000... Children fill gaps in between.
Includes TensorRT-LLM table summarization for parent chunks.

IMPORTANT FIX:
Docling can represent tables as TEXT items with label=DocItemLabel.TABLE.
We now treat those as item_type='table' so parent chunks include table_summary.

Also:
- Always writes "table_summary" key (string or None) for table parents
- If a TABLE item has no structured cells, we still create row-children from text lines
"""

import json
import logging
import re
import os
from typing import List, Dict, Any, Tuple, Optional, Iterable
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

from docling_core.types.doc import DocItemLabel

from app.db.mongo import db
from app.utils.embedding import embed_chunks_batch
from app.utils.lance_client import insert_chunk_embeddings, delete_chunks_by_version
from app.utils.document_metadata import extract_document_metadata

logger = logging.getLogger(__name__)

TRTLLM_API_URL = os.getenv("TRTLLM_API_URL", "http://localhost:8000")
TRTLLM_MODEL_NAME = os.getenv("TRTLLM_MODEL_NAME", "meta-llama/Meta-Llama-3-8B-Instruct")
TRTLLM_TIMEOUT = float(os.getenv("TRTLLM_TIMEOUT", "60.0"))

PARENT_SEQ_INCREMENT = 10000
CHILD_SEQ_START_OFFSET = 1


# ----------------------------
# Small utilities
# ----------------------------
import os
import time
import json
import logging
import httpx

logger = logging.getLogger(__name__)

TRTLLM_API_URL = os.getenv("TRTLLM_API_URL", "http://localhost:8000")
TRTLLM_MODEL_NAME = os.getenv("TRTLLM_MODEL_NAME", "meta-llama/Meta-Llama-3-8B-Instruct")
TRTLLM_TIMEOUT = float(os.getenv("TRTLLM_TIMEOUT", "60.0"))

def summarize_table_content(table_text: str, heading_context=None) -> str:
    heading_context = heading_context or []
    if not table_text or len(table_text.strip()) < 5:
        logger.warning("[TRTLLM] summarize_table_content called with empty/short table_text")
        return ""

    prompt = (
        "Summarize this table for retrieval. Return concise, factual summary.\n\n"
        f"Section context: {' > '.join(heading_context[-5:])}\n\n"
        f"Table:\n{table_text[:12000]}"   # protect server; avoid huge prompts
    )

    payload = {
        "model": TRTLLM_MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 200
    }

    url = f"{TRTLLM_API_URL.rstrip('/')}/v1/chat/completions"

    t0 = time.time()
    logger.info(
        f"[TRTLLM][REQ] url={url} model={TRTLLM_MODEL_NAME} timeout={TRTLLM_TIMEOUT} "
        f"prompt_len={len(prompt)} headings={heading_context[-2:]}"
    )

    try:
        with httpx.Client(timeout=TRTLLM_TIMEOUT) as client:
            resp = client.post(url, json=payload)

        dt_ms = int((time.time() - t0) * 1000)
        logger.info(f"[TRTLLM][RESP] status={resp.status_code} dt_ms={dt_ms}")

        if resp.status_code >= 400:
            body_snip = (resp.text or "")[:600]
            logger.error(f"[TRTLLM][HTTP_ERROR] status={resp.status_code} body_snip={body_snip}")
            return ""

        try:
            data = resp.json()
        except Exception as je:
            body_snip = (resp.text or "")[:600]
            logger.error(
                f"[TRTLLM][JSON_PARSE_FAIL] err_type={type(je).__name__} err={je} body_snip={body_snip}",
                exc_info=True
            )
            return ""

        # OpenAI-style response parsing
        try:
            content = data["choices"][0]["message"]["content"]
            content = (content or "").strip()
            if not content:
                logger.warning(f"[TRTLLM][EMPTY_CONTENT] raw_keys={list(data.keys())}")
            return content
        except Exception as pe:
            logger.error(
                f"[TRTLLM][PARSE_FAIL] err_type={type(pe).__name__} err={pe} data_keys={list(data.keys())}",
                exc_info=True
            )
            return ""

    except httpx.ConnectError as e:
        logger.error(f"[TRTLLM][CONNECT_ERROR] url={url} err={e}", exc_info=True)
        return ""
    except httpx.ReadTimeout as e:
        logger.error(f"[TRTLLM][TIMEOUT] url={url} timeout={TRTLLM_TIMEOUT} err={e}", exc_info=True)
        return ""
    except Exception as e:
        logger.error(f"[TRTLLM][UNKNOWN_FAIL] url={url} err_type={type(e).__name__} err={e}", exc_info=True)
        return ""

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(text: str) -> str:
    normalized = (text or "").lower()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def split_into_sentences(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text or "")
    return [s.strip() for s in sentences if s.strip()]


def get_page_numbers_from_item(item) -> List[int]:
    page_numbers: List[int] = []
    if hasattr(item, "prov") and item.prov:
        for prov in item.prov:
            if hasattr(prov, "page_no") and prov.page_no:
                page_numbers.append(prov.page_no)
    return sorted(list(set(page_numbers))) if page_numbers else []


def _is_table_label(lbl: Any) -> bool:
    # robust check: enum compare + string fallback
    return (lbl == DocItemLabel.TABLE) or str(lbl).endswith(".TABLE")


def _is_heading_label(lbl: Any) -> bool:
    s = str(lbl).replace("DocItemLabel.", "").lower()
    return ("heading" in s) or ("title" in s)


def extract_table_metadata(table_item) -> Dict[str, Any]:
    metadata = {
        "table_row_count": 0,
        "table_col_count": 0,
        "table_has_headers": False,
        "table_cell_count": 0
    }

    table_data = getattr(table_item, "data", None)
    if table_data and hasattr(table_data, "table_cells"):
        cells = table_data.table_cells
        if cells:
            metadata["table_cell_count"] = len(cells)

            max_row = max((getattr(c, "end_row_offset_idx", 0) for c in cells), default=0)
            max_col = max((getattr(c, "end_col_offset_idx", 0) for c in cells), default=0)

            metadata["table_row_count"] = max_row
            metadata["table_col_count"] = max_col
            metadata["table_has_headers"] = any(
                getattr(c, "column_header", False) or getattr(c, "row_header", False)
                for c in cells
            )

    return metadata


# ----------------------------
# Child extraction
# ----------------------------
def extract_text_item_children(
    text_item,
    parent_id: str,
    parent_seq_id: int,
    file_version_id: str,
    doc_id: str,
    dataroom_id: str,
    page_numbers: List[int],
    heading_context: List[str],
    doc_metadata: Dict[str, Any]
) -> List[Dict[str, Any]]:
    children: List[Dict[str, Any]] = []

    text = text_item.text if hasattr(text_item, "text") else ""
    if not text or len(text.strip()) < 10:
        return children

    label = str(getattr(text_item, "label", "text")).replace("DocItemLabel.", "").lower()
    sentences = split_into_sentences(text)

    child_seq_id = parent_seq_id + CHILD_SEQ_START_OFFSET
    now = _now_iso()

    for sent_idx, sentence in enumerate(sentences):
        if len(sentence.strip()) < 10:
            continue

        child_id = f"c_{file_version_id}_{parent_seq_id}_text_{sent_idx}"
        children.append({
            "_id": child_id,
            "chunk_id": child_id,
            "type": "child",
            "seq_id": child_seq_id,
            "parent_chunk_id": parent_id,

            "doc_id": doc_id,
            "fileid": doc_id,
            "dataroom_id": dataroom_id,
            "file_version_id": file_version_id,

            "text": sentence.strip(),
            "normalized_text": normalize_text(sentence.strip()),

            "block_type": "sentence",
            "source_type": "text_item",
            "text_item_label": label,

            "page_number": page_numbers[0] if page_numbers else None,
            "page_range": [page_numbers[0], page_numbers[-1]] if page_numbers else [1, 1],
            "heading_context": heading_context,
            "section_path": " > ".join(heading_context) if heading_context else "",

            "char_count": len(sentence),
            "embedding": None,
            "document_metadata": doc_metadata,

            "created_at": now,
            "updated_at": now
        })
        child_seq_id += 1

    return children


def extract_table_children_structured(
    table_item,
    parent_id: str,
    parent_seq_id: int,
    file_version_id: str,
    doc_id: str,
    dataroom_id: str,
    page_numbers: List[int],
    heading_context: List[str],
    doc_metadata: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Uses Docling structured cells (table_cells) if present.
    """
    children: List[Dict[str, Any]] = []
    table_data = getattr(table_item, "data", None)
    if not (table_data and hasattr(table_data, "table_cells")):
        return children

    table_cells = table_data.table_cells
    if not table_cells:
        return children

    rows_dict = defaultdict(list)
    for cell in table_cells:
        start_row = getattr(cell, "start_row_offset_idx", 0)
        end_row = getattr(cell, "end_row_offset_idx", 1)
        start_col = getattr(cell, "start_col_offset_idx", 0)
        cell_text = getattr(cell, "text", "") or ""
        is_header = getattr(cell, "column_header", False) or getattr(cell, "row_header", False)

        for row_idx in range(start_row, end_row):
            rows_dict[row_idx].append({
                "col": start_col,
                "text": cell_text,
                "is_header": is_header
            })

    child_seq_id = parent_seq_id + CHILD_SEQ_START_OFFSET
    now = _now_iso()

    for row_idx in sorted(rows_dict.keys()):
        row_cells = sorted(rows_dict[row_idx], key=lambda x: x["col"])
        row_text = " | ".join(c["text"] for c in row_cells).strip()

        if not row_text or len(row_text) < 5:
            continue

        child_id = f"c_{file_version_id}_{parent_seq_id}_row_{row_idx}"
        is_header_row = any(c["is_header"] for c in row_cells)

        children.append({
            "_id": child_id,
            "chunk_id": child_id,
            "type": "child",
            "seq_id": child_seq_id,
            "parent_chunk_id": parent_id,

            "doc_id": doc_id,
            "fileid": doc_id,
            "dataroom_id": dataroom_id,
            "file_version_id": file_version_id,

            "text": row_text,
            "normalized_text": normalize_text(row_text),

            "block_type": "table_row",
            "source_type": "table_item",
            "table_row_index": row_idx,
            "table_is_header_row": is_header_row,
            "table_cell_count": len(row_cells),

            "page_number": page_numbers[0] if page_numbers else None,
            "page_range": [page_numbers[0], page_numbers[-1]] if page_numbers else [1, 1],
            "heading_context": heading_context,
            "section_path": " > ".join(heading_context) if heading_context else "",

            "char_count": len(row_text),
            "embedding": None,
            "document_metadata": doc_metadata,

            "created_at": now,
            "updated_at": now
        })
        child_seq_id += 1

    return children


def extract_table_children_from_text_lines(
    table_text: str,
    parent_id: str,
    parent_seq_id: int,
    file_version_id: str,
    doc_id: str,
    dataroom_id: str,
    page_numbers: List[int],
    heading_context: List[str],
    doc_metadata: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Fallback for DocItemLabel.TABLE that is actually in document.texts and has no .data.table_cells.
    Creates row-level children by splitting non-empty lines.
    """
    children: List[Dict[str, Any]] = []
    if not table_text:
        return children

    lines = [ln.strip() for ln in (table_text or "").splitlines() if ln.strip()]
    if not lines:
        return children

    child_seq_id = parent_seq_id + CHILD_SEQ_START_OFFSET
    now = _now_iso()

    for i, line in enumerate(lines):
        if len(line) < 5:
            continue

        child_id = f"c_{file_version_id}_{parent_seq_id}_row_{i}"
        children.append({
            "_id": child_id,
            "chunk_id": child_id,
            "type": "child",
            "seq_id": child_seq_id,
            "parent_chunk_id": parent_id,

            "doc_id": doc_id,
            "fileid": doc_id,
            "dataroom_id": dataroom_id,
            "file_version_id": file_version_id,

            "text": line,
            "normalized_text": normalize_text(line),

            "block_type": "table_row",
            "source_type": "table_text_item",
            "table_row_index": i,
            "table_is_header_row": (i == 0),  # heuristic

            "page_number": page_numbers[0] if page_numbers else None,
            "page_range": [page_numbers[0], page_numbers[-1]] if page_numbers else [1, 1],
            "heading_context": heading_context,
            "section_path": " > ".join(heading_context) if heading_context else "",

            "char_count": len(line),
            "embedding": None,
            "document_metadata": doc_metadata,

            "created_at": now,
            "updated_at": now
        })
        child_seq_id += 1

    return children


def extract_picture_children(
    picture_item,
    parent_id: str,
    parent_seq_id: int,
    file_version_id: str,
    doc_id: str,
    dataroom_id: str,
    page_numbers: List[int],
    heading_context: List[str],
    doc_metadata: Dict[str, Any]
) -> List[Dict[str, Any]]:
    children: List[Dict[str, Any]] = []

    caption = getattr(picture_item, "caption", None)
    caption_text = caption.text if caption and hasattr(caption, "text") else ""
    ocr_text = getattr(picture_item, "text", "") or ""
    full_text = f"{caption_text}\n{ocr_text}".strip() if caption_text else ocr_text

    if full_text and len(full_text) > 5:
        child_id = f"c_{file_version_id}_{parent_seq_id}_picture_0"
        child_seq_id = parent_seq_id + CHILD_SEQ_START_OFFSET
        now = _now_iso()

        children.append({
            "_id": child_id,
            "chunk_id": child_id,
            "type": "child",
            "seq_id": child_seq_id,
            "parent_chunk_id": parent_id,

            "doc_id": doc_id,
            "fileid": doc_id,
            "dataroom_id": dataroom_id,
            "file_version_id": file_version_id,

            "text": full_text,
            "normalized_text": normalize_text(full_text),

            "block_type": "picture",
            "source_type": "picture_item",
            "caption": caption_text,

            "page_number": page_numbers[0] if page_numbers else None,
            "page_range": [page_numbers[0], page_numbers[-1]] if page_numbers else [1, 1],
            "heading_context": heading_context,
            "section_path": " > ".join(heading_context) if heading_context else "",

            "char_count": len(full_text),
            "embedding": None,
            "document_metadata": doc_metadata,

            "created_at": now,
            "updated_at": now
        })

    return children


def extract_key_value_children(
    kv_item,
    parent_id: str,
    parent_seq_id: int,
    file_version_id: str,
    doc_id: str,
    dataroom_id: str,
    page_numbers: List[int],
    heading_context: List[str],
    doc_metadata: Dict[str, Any]
) -> List[Dict[str, Any]]:
    children: List[Dict[str, Any]] = []

    key = getattr(kv_item, "key", None)
    value = getattr(kv_item, "value", None)

    key_text = key.text if key and hasattr(key, "text") else ""
    value_text = value.text if value and hasattr(value, "text") else ""

    if not key_text and not value_text:
        return children

    combined = f"{key_text}: {value_text}".strip() if key_text and value_text else (key_text or value_text)
    if not combined or len(combined) <= 5:
        return children

    child_id = f"c_{file_version_id}_{parent_seq_id}_kv_0"
    child_seq_id = parent_seq_id + CHILD_SEQ_START_OFFSET
    now = _now_iso()

    children.append({
        "_id": child_id,
        "chunk_id": child_id,
        "type": "child",
        "seq_id": child_seq_id,
        "parent_chunk_id": parent_id,

        "doc_id": doc_id,
        "fileid": doc_id,
        "dataroom_id": dataroom_id,
        "file_version_id": file_version_id,

        "text": combined,
        "normalized_text": normalize_text(combined),

        "block_type": "key_value",
        "source_type": "key_value_item",
        "key": key_text,
        "value": value_text,

        "page_number": page_numbers[0] if page_numbers else None,
        "page_range": [page_numbers[0], page_numbers[-1]] if page_numbers else [1, 1],
        "heading_context": heading_context,
        "section_path": " > ".join(heading_context) if heading_context else "",

        "char_count": len(combined),
        "embedding": None,
        "document_metadata": doc_metadata,

        "created_at": now,
        "updated_at": now
    })

    return children


# ----------------------------
# Core chunking
# ----------------------------
def create_parent_child_chunks(
    conv_result,
    doc_id: str,
    dataroom_id: str,
    file_version_id: str,
    max_tokens: int = 512,
    output_dir: str = None
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Create parent-child chunks from Docling conversion result.

    Parents have seq_id: 10000, 20000, 30000...
    Children fill gaps: 10001, 10002... 19999, then next parent at 20000.

    FIX:
      - Treat DocItemLabel.TABLE inside document.texts as item_type='table'
      - Always add "table_summary" key for table parents
      - Fallback row children from text-lines when no structured table cells exist
    """
    document = conv_result.document
    filename = document.origin.filename if hasattr(document.origin, "filename") else "unknown"
    doc_metadata = extract_document_metadata(conv_result, doc_id, filename or doc_id)

    parent_chunks: List[Dict[str, Any]] = []
    child_chunks: List[Dict[str, Any]] = []
    parent_index = 0
    now_iso = _now_iso()

    current_heading_context: List[str] = []

    # ---------- Build unified item list ----------
    all_items: List[Tuple[str, Any]] = []

    # TEXTS (some of these are TABLEs in Docling)
    if hasattr(document, "texts") and document.texts:
        for it in document.texts:
            lbl = getattr(it, "label", None)
            if _is_table_label(lbl):
                all_items.append(("table", it))
            else:
                all_items.append(("text", it))

    # TABLES (structured tables if provided separately)
    if hasattr(document, "tables") and document.tables:
        all_items.extend([("table", it) for it in document.tables])

    if hasattr(document, "pictures") and document.pictures:
        all_items.extend([("picture", it) for it in document.pictures])

    if hasattr(document, "key_value_items") and document.key_value_items:
        all_items.extend([("key_value", it) for it in document.key_value_items])

    logger.info(f"Processing {len(all_items)} items from document")

    for item_type, item in all_items:
        # Parents at 10000, 20000, 30000... (not 0)
        parent_seq_id = (parent_index + 1) * PARENT_SEQ_INCREMENT

        # Update heading context (only for headings/titles)
        if item_type == "text":
            lbl = getattr(item, "label", None)
            if _is_heading_label(lbl):
                t = item.text if hasattr(item, "text") else ""
                if t:
                    current_heading_context.append(t.strip())
                    # keep it bounded (optional but prevents massive context)
                    if len(current_heading_context) > 8:
                        current_heading_context = current_heading_context[-8:]

        # Extract text depending on item_type
        if item_type in ("text", "table"):
            text = item.text if hasattr(item, "text") else ""
        elif item_type == "picture":
            caption = getattr(item, "caption", None)
            caption_text = caption.text if caption and hasattr(caption, "text") else ""
            ocr_text = getattr(item, "text", "") or ""
            text = f"{caption_text}\n{ocr_text}".strip() if caption_text else ocr_text
        elif item_type == "key_value":
            key = getattr(item, "key", None)
            value = getattr(item, "value", None)
            key_text = key.text if key and hasattr(key, "text") else ""
            value_text = value.text if value and hasattr(value, "text") else ""
            text = f"{key_text}: {value_text}".strip() if key_text and value_text else (key_text or value_text)
        else:
            text = ""

        if not text or len(text.strip()) < 5:
            continue

        page_numbers = get_page_numbers_from_item(item)
        parent_id = f"p_{file_version_id}_{parent_seq_id}"

        parent_chunk: Dict[str, Any] = {
            "_id": parent_id,
            "chunk_id": parent_id,
            "type": "parent",
            "seq_id": parent_seq_id,

            "doc_id": doc_id,
            "fileid": doc_id,
            "dataroom_id": dataroom_id,
            "file_version_id": file_version_id,

            "text": text,
            "normalized_text": normalize_text(text),

            "block_type": item_type,
            "source_type": f"{item_type}_item",

            "page_number": page_numbers[0] if page_numbers else None,
            "page_range": [page_numbers[0], page_numbers[-1]] if page_numbers else [1, 1],

            "heading_context": current_heading_context.copy(),
            "section_path": " > ".join(current_heading_context) if current_heading_context else "",

            "char_count": len(text),
            "embedding": None,
            "is_active": True,
            "document_metadata": doc_metadata,

            "created_at": now_iso,
            "updated_at": now_iso,
        }

        # Type-specific metadata
        if item_type == "text":
            lbl = str(getattr(item, "label", "text")).replace("DocItemLabel.", "").lower()
            parent_chunk["text_item_label"] = lbl

        elif item_type == "table":
            # Always include these keys for tables
            parent_chunk["table_metadata"] = extract_table_metadata(item)

            # Always set table_summary key (string or None)
            try:
                table_summary = summarize_table_content(text, current_heading_context.copy())
                parent_chunk["table_summary"] = table_summary if table_summary else None
                if parent_chunk["table_summary"]:
                    logger.info(f"Generated table_summary for parent {parent_id} (len={len(parent_chunk['table_summary'])})")
                else:
                    logger.debug(f"table_summary is None/empty for parent {parent_id}")
            except Exception as e:
                logger.error(f"Error summarizing table for parent {parent_id}: {e}", exc_info=True)
                parent_chunk["table_summary"] = None

        elif item_type == "picture":
            caption = getattr(item, "caption", None)
            parent_chunk["caption"] = caption.text if caption and hasattr(caption, "text") else ""

        elif item_type == "key_value":
            key = getattr(item, "key", None)
            value = getattr(item, "value", None)
            parent_chunk["key"] = key.text if key and hasattr(key, "text") else ""
            parent_chunk["value"] = value.text if value and hasattr(value, "text") else ""

        parent_chunks.append(parent_chunk)

        # Children
        children: List[Dict[str, Any]] = []
        if item_type == "text":
            children = extract_text_item_children(
                item, parent_id, parent_seq_id, file_version_id, doc_id, dataroom_id,
                page_numbers, current_heading_context.copy(), doc_metadata
            )

        elif item_type == "table":
            # Try structured cells first
            children = extract_table_children_structured(
                item, parent_id, parent_seq_id, file_version_id, doc_id, dataroom_id,
                page_numbers, current_heading_context.copy(), doc_metadata
            )
            # Fallback: row children from plain text lines
            if not children:
                children = extract_table_children_from_text_lines(
                    text, parent_id, parent_seq_id, file_version_id, doc_id, dataroom_id,
                    page_numbers, current_heading_context.copy(), doc_metadata
                )

        elif item_type == "picture":
            children = extract_picture_children(
                item, parent_id, parent_seq_id, file_version_id, doc_id, dataroom_id,
                page_numbers, current_heading_context.copy(), doc_metadata
            )

        elif item_type == "key_value":
            children = extract_key_value_children(
                item, parent_id, parent_seq_id, file_version_id, doc_id, dataroom_id,
                page_numbers, current_heading_context.copy(), doc_metadata
            )

        child_chunks.extend(children)
        parent_index += 1

    # Deduplicate parent chunks (optional but helps if Docling duplicates tables in texts + tables)
    parent_chunks = deduplicate_parent_chunks(parent_chunks)

    logger.info(f"Created {len(parent_chunks)} parents and {len(child_chunks)} children")

    # Embeddings (child chunks only)
    enable_embeddings = os.getenv("ENABLE_EMBEDDINGS_DURING_PARSING", "false").lower() == "true"
    if enable_embeddings and child_chunks:
        try:
            logger.info(f"Generating embeddings for {len(child_chunks)} children...")
            embeddings = embed_chunks_batch(child_chunks, show_progress=False, batch_size=16)
            for child, emb in zip(child_chunks, embeddings):
                child["embedding"] = emb
            logger.info(f"Generated {len(embeddings)} embeddings")
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}", exc_info=True)

    # Store in DB
    if parent_chunks or child_chunks:
        store_parent_child_chunks_in_db(parent_chunks, child_chunks, file_version_id)

    # Save to JSON
    output_path = ""
    if output_dir:
        parent_path = str(Path(output_dir) / f"{doc_id}_parent_chunks.json")
        child_path = str(Path(output_dir) / f"{doc_id}_child_chunks.json")
        save_chunks_to_json(parent_chunks, parent_path)
        save_chunks_to_json(child_chunks, child_path)
        output_path = parent_path

    return parent_chunks, child_chunks, output_path


# ----------------------------
# DB / file IO
# ----------------------------
def store_parent_child_chunks_in_db(
    parent_chunks: List[Dict[str, Any]],
    child_chunks: List[Dict[str, Any]],
    file_version_id: str
) -> None:
    try:
        delete_result = db.chunks.delete_many({"file_version_id": file_version_id})
        if delete_result.deleted_count > 0:
            logger.info(f"Deleted {delete_result.deleted_count} old chunks")

        # Lance best-effort delete
        delete_chunks_by_version(file_version_id)

        if parent_chunks:
            db.chunks.insert_many(parent_chunks, ordered=False)
            logger.info(f"Stored {len(parent_chunks)} parent chunks")

        if child_chunks:
            db.chunks.insert_many(child_chunks, ordered=False)
            logger.info(f"Stored {len(child_chunks)} child chunks")

        # Store embeddings for children that have them
        child_chunks_with_embeddings = [c for c in child_chunks if c.get("embedding") is not None]
        if child_chunks_with_embeddings:
            lance_count = insert_chunk_embeddings(child_chunks_with_embeddings)
            logger.info(f"Stored {lance_count} embeddings in LanceDB")

    except Exception as e:
        logger.error(f"Error storing chunks: {e}", exc_info=True)
        raise


def save_chunks_to_json(chunks: List[Dict[str, Any]], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(chunks)} chunks to {output_path}")


# ----------------------------
# Helpers you import elsewhere
# ----------------------------
def get_parent_for_child(child_id: str) -> Optional[Dict[str, Any]]:
    child = db.chunks.find_one({"_id": child_id, "type": "child"})
    if not child:
        return None
    pid = child.get("parent_chunk_id")
    if not pid:
        return None
    return db.chunks.find_one({"_id": pid, "type": "parent"})


def get_children_for_parent(parent_id: str) -> List[Dict[str, Any]]:
    return list(db.chunks.find({"parent_chunk_id": parent_id, "type": "child"}).sort("seq_id", 1))


def batch_get_parents(parent_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    parents = db.chunks.find({"_id": {"$in": parent_ids}, "type": "parent"})
    return {p["_id"]: p for p in parents}


def deduplicate_parent_chunks(parent_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Removes duplicate parents caused by Docling sometimes emitting the same table both in texts and tables.
    Dedup key: (block_type, page_range, normalized_text[:500])
    Keeps the first seen chunk.
    """
    seen = set()
    out: List[Dict[str, Any]] = []
    for p in parent_chunks:
        bt = p.get("block_type", "")
        pr = tuple(p.get("page_range", []) or [])
        nt = (p.get("normalized_text") or "")[:500]
        key = (bt, pr, nt)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def search_and_retrieve_with_parent_context(
    child_hits: List[Dict[str, Any]],
    *,
    include_parent: bool = True,
    include_siblings: bool = False,
    max_siblings: int = 30
) -> List[Dict[str, Any]]:
    """
    Takes child search hits (from OS/Lance/anywhere) and enriches them using Mongo:
      - attaches parent chunk under key "parent"
      - optionally attaches siblings under key "siblings"

    This is Mongo-only enrichment; it does NOT run search itself.
    """
    if not child_hits:
        return []

    # Collect child ids + parent ids
    parent_ids: List[str] = []
    for ch in child_hits:
        pid = ch.get("parent_chunk_id")
        if pid:
            parent_ids.append(pid)

    parents_by_id = batch_get_parents(list(set(parent_ids))) if include_parent else {}

    enriched: List[Dict[str, Any]] = []
    for ch in child_hits:
        item = dict(ch)

        pid = item.get("parent_chunk_id")
        if include_parent and pid:
            item["parent"] = parents_by_id.get(pid)

        if include_siblings and pid:
            sibs = get_children_for_parent(pid)
            # optional: remove self
            sibs = [s for s in sibs if s.get("_id") != item.get("_id")]
            item["siblings"] = sibs[:max_siblings]

        enriched.append(item)

    return enriched
