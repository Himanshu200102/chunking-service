# app/utils/structure_aware_chunks.py
import json
import logging
import re
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from datetime import datetime, timezone

from docling.chunking import HierarchicalChunker
from app.db.mongo import db
from app.utils.embedding import embed_chunks_batch
from app.utils.lance_client import insert_chunk_embeddings, delete_chunks_by_version
from app.utils.document_metadata import extract_document_metadata
logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """
    Normalize text for better matching and search.
    - Lowercase
    - Remove extra whitespace
    - Remove special characters (optional)
    """
    # Lowercase
    normalized = text.lower()
    # Replace multiple spaces/newlines with single space
    normalized = re.sub(r'\s+', ' ', normalized)
    # Strip leading/trailing whitespace
    normalized = normalized.strip()
    return normalized


def extract_table_schema(chunk, block_type: str) -> Optional[Dict[str, Any]]:
    """
    Extract table schema if the chunk contains a table.
    
    Returns:
        Table schema dict or None
    """
    if block_type != "table":
        return None
    
    # Try to extract table structure from chunk metadata
    table_schema = {
        "columns": [],
        "row_count": 0,
        "has_header": False
    }
    
    # If chunk has table data in doc_items, extract it
    if hasattr(chunk, 'meta') and chunk.meta and hasattr(chunk.meta, 'doc_items'):
        for item in chunk.meta.doc_items:
            if hasattr(item, 'label') and 'table' in str(item.label).lower():
                # Extract table metadata if available
                # This is a placeholder - adjust based on actual Docling table structure
                if hasattr(item, 'data') and item.data:
                    table_schema["columns"] = getattr(item.data, 'columns', [])
                    table_schema["row_count"] = getattr(item.data, 'row_count', 0)
                    table_schema["has_header"] = getattr(item.data, 'has_header', False)
                break
    
    return table_schema if table_schema["columns"] or table_schema["row_count"] > 0 else None


def extract_figure_id(chunk, block_type: str) -> Optional[str]:
    """
    Extract figure ID if the chunk contains a figure/image.
    
    Returns:
        Figure ID string or None
    """
    if block_type not in ["picture", "figure", "image"]:
        return None
    
    # Try to extract figure reference from chunk metadata
    if hasattr(chunk, 'meta') and chunk.meta and hasattr(chunk.meta, 'doc_items'):
        for item in chunk.meta.doc_items:
            if hasattr(item, 'label') and any(fig_type in str(item.label).lower() 
                                              for fig_type in ["picture", "figure", "image"]):
                # Extract figure ID if available
                if hasattr(item, 'self_ref'):
                    return item.self_ref
                break
    
    return None


def create_chunks(
    conv_result,
    doc_id: str,
    dataroom_id: str,
    file_version_id: str,
    max_tokens: int = 512,
    output_dir: str = None
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Create chunks from Docling conversion result.
    """
    document = conv_result.document
    filename = document.origin.filename if hasattr(document.origin, 'filename') else 'unknown'
    doc_metadata = extract_document_metadata(conv_result, doc_id, filename or doc_id)
    logger.info(f"Extracted metadata: {doc_metadata}")
    
    chunker = HierarchicalChunker(
        max_tokens=max_tokens,
        include_metadata=True
    )
    
    chunk_iter = chunker.chunk(document)
    
    chunks_with_metadata = []
    chunk_index = 0
    seq_id = 0  # Global sequence counter - starts at 0
    now_iso = datetime.now(timezone.utc).isoformat()
    
    for chunk in chunk_iter:
        # Extract section headers directly from meta.headings
        heading_context = []
        if chunk.meta and chunk.meta.headings:
            heading_context = chunk.meta.headings
        
        # Create section_path from heading hierarchy
        section_path = " > ".join(heading_context) if heading_context else ""
        
        # Get page numbers from doc_items provenance
        page_numbers = []
        block_types = []
        
        if chunk.meta and chunk.meta.doc_items:
            for item in chunk.meta.doc_items:
                if hasattr(item, 'label') and item.label:
                    block_type_str = str(item.label).replace('DocItemLabel.', '').lower()
                    block_types.append(block_type_str)
                
                if hasattr(item, 'prov') and item.prov:
                    for prov in item.prov:
                        if hasattr(prov, 'page_no') and prov.page_no:
                            page_numbers.append(prov.page_no)
        
        page_numbers = sorted(list(set(page_numbers))) if page_numbers else []
        
        if block_types:
            from collections import Counter
            block_type_counts = Counter(block_types)
            block_type = block_type_counts.most_common(1)[0][0]
        else:
            block_type = "text"
        
        chunk_id = f"c_{file_version_id}_{chunk_index}"
        text = chunk.text
        normalized_text = normalize_text(text)
        
        table_schema = extract_table_schema(chunk, block_type)
        figure_id = extract_figure_id(chunk, block_type)
        
        chunk_doc = {
            "_id": chunk_id,
            "chunk_id": chunk_id,
            "seq_id": seq_id,  # Assign current seq_id (0, 1, 2, 3, ...)
            "doc_id": doc_id,
            "fileid": doc_id,
            "dataroom_id": dataroom_id,
            "file_version_id": file_version_id,
            "page_number": page_numbers[0] if page_numbers else None,
            "page_range": [page_numbers[0], page_numbers[-1]] if page_numbers else [1, 1],
            "section_path": section_path,
            "heading_context": heading_context,
            "block_type": block_type,
            "chunk_index": chunk_index,
            "text": text,
            "normalized_text": normalized_text,
            "embedding": None,
            "char_count": len(text),
            "token_count": max_tokens,
            "is_active": True,
            "document_metadata": {
                "doc_id": doc_metadata.get("doc_id"),
                "doc_title": doc_metadata.get("doc_title"),
                "doc_type": doc_metadata.get("doc_type"),
                "sub_type": doc_metadata.get("sub_type"),
                "year": doc_metadata.get("year"),
                "version": doc_metadata.get("version"),
                "jurisdiction": doc_metadata.get("jurisdiction"),
                "category": doc_metadata.get("category"),
                "party": doc_metadata.get("party"),
                "effective_date": doc_metadata.get("effective_date"),
                "published_date": doc_metadata.get("published_date"),
                "entity": doc_metadata.get("entity"),
                "risk_score": doc_metadata.get("risk_score")
            },
            "created_at": now_iso,
            "updated_at": now_iso
        }
        
        if table_schema:
            chunk_doc["table_schema"] = table_schema
        
        if figure_id:
            chunk_doc["figure_id"] = figure_id
        
        chunks_with_metadata.append(chunk_doc)
        
        # Increment counters AFTER appending to list
        seq_id += 1
        chunk_index += 1
        
        logger.debug(f"Created chunk: seq_id={seq_id - 1}, chunk_index={chunk_index - 1}, chunk_id={chunk_id}")
    
    logger.info(f"Created {len(chunks_with_metadata)} chunks for file_version_id={file_version_id}")
    logger.info(f"seq_id range: 0 to {seq_id - 1} (total: {seq_id} chunks)")
    
    # Generate embeddings (disable progress bar to avoid performance issues)
    import os
    enable_embeddings = os.getenv("ENABLE_EMBEDDINGS_DURING_PARSING", "false").lower() == "true"
    
    if enable_embeddings:
        try:
            logger.info(f"Starting embedding generation for {len(chunks_with_metadata)} chunks...")
            embeddings = embed_chunks_batch(
                chunks_with_metadata,
                show_progress=False,
                batch_size=16
            )
            
            # Add embeddings to chunks
            for chunk, embedding in zip(chunks_with_metadata, embeddings):
                chunk["embedding"] = embedding
            
            logger.info(f"✅ Successfully generated embeddings for {len(embeddings)} chunks")
        except Exception as e:
            logger.error(f"❌ Failed to generate embeddings: {e}", exc_info=True)
    else:
        logger.warning(f"⚠️  Embedding generation DISABLED during parsing (ENABLE_EMBEDDINGS_DURING_PARSING=false)")
        logger.warning(f"⚠️  Chunks will be saved without embeddings. LanceDB will generate embeddings during sync.")
    
    # Store chunks in MongoDB
    if chunks_with_metadata:
        store_chunks_in_db(chunks_with_metadata, file_version_id)
    
    # Save to JSON file
    output_path = str(Path(output_dir) / f"{doc_id}_chunks.json") if output_dir else f"{doc_id}_chunks.json"
    save_chunks_to_json(chunks_with_metadata, output_path)
    
    return chunks_with_metadata, output_path



def store_chunks_in_db(chunks: List[Dict[str, Any]], file_version_id: str) -> None:
    """
    Store chunks in MongoDB with strict data sanitization.
    Removes 'Not available' strings and ensures proper types BEFORE storing.
    
    Args:
        chunks: List of chunk documents
        file_version_id: File version ID
    """
    try:
        def sanitize_value(val, key_name: str = ""):
            """Recursively sanitize a value, handling 'Not available' and type mismatches."""
            if val is None or val == "Not available" or val == "N/A":
                # Return appropriate default based on field type
                if key_name in ["year", "page_number", "char_count", "token_count", "seq_id", "chunk_index"]:
                    return None  # int fields -> None
                elif key_name in ["text", "section_path", "block_type", "doc_id", "file_version_id", "chunk_id", "_id", "fileid", "dataroom_id"]:
                    return ""  # required string fields -> empty string
                else:
                    return None
            
            if isinstance(val, dict):
                # Recursively sanitize nested dicts
                return {k: sanitize_value(v, k) for k, v in val.items()}
            
            elif isinstance(val, list):
                # Handle lists
                if not val:
                    return []
                
                # If list of strings (heading_context, etc.)
                if all(isinstance(x, str) for x in val):
                    return [sanitize_value(x, key_name) for x in val if x and x != "Not available"]
                
                # If list of ints (page_range, etc.)
                elif all(isinstance(x, (int, type(None))) for x in val):
                    return [x if x is not None and x != "Not available" else 1 for x in val if x is not None]
                
                else:
                    # Mixed types - try to clean what we can
                    return [sanitize_value(x, key_name) for x in val if x is not None]
            
            return val
        
        def sanitize_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
            """Sanitize a single chunk document."""
            sanitized = {}
            
            for key, val in chunk.items():
                sanitized[key] = sanitize_value(val, key)
            
            # Ensure critical fields exist and are valid types
            if "page_number" in sanitized and (sanitized["page_number"] == "Not available" or sanitized["page_number"] is None):
                sanitized["page_number"] = None
            
            if "page_range" in sanitized:
                if not isinstance(sanitized["page_range"], list) or not sanitized["page_range"]:
                    sanitized["page_range"] = [1, 1]
                else:
                    # Ensure page_range is list of ints, not strings
                    try:
                        sanitized["page_range"] = [int(x) if x != "Not available" else 1 for x in sanitized["page_range"]]
                    except (ValueError, TypeError):
                        sanitized["page_range"] = [1, 1]
            
            if "seq_id" in sanitized:
                try:
                    if sanitized["seq_id"] == "Not available" or sanitized["seq_id"] is None:
                        sanitized["seq_id"] = None
                    else:
                        sanitized["seq_id"] = int(sanitized["seq_id"])
                except (ValueError, TypeError):
                    sanitized["seq_id"] = None
            
            if "char_count" in sanitized:
                try:
                    if sanitized["char_count"] == "Not available" or sanitized["char_count"] is None:
                        sanitized["char_count"] = 0
                    else:
                        sanitized["char_count"] = int(sanitized["char_count"])
                except (ValueError, TypeError):
                    sanitized["char_count"] = 0
            
            if "token_count" in sanitized:
                try:
                    if sanitized["token_count"] == "Not available" or sanitized["token_count"] is None:
                        sanitized["token_count"] = 0
                    else:
                        sanitized["token_count"] = int(sanitized["token_count"])
                except (ValueError, TypeError):
                    sanitized["token_count"] = 0
            
            # Clean document_metadata
            if "document_metadata" in sanitized and isinstance(sanitized["document_metadata"], dict):
                doc_meta = sanitized["document_metadata"]
                
                # Clean year field
                if "year" in doc_meta:
                    try:
                        if doc_meta["year"] == "Not available" or doc_meta["year"] is None:
                            doc_meta["year"] = None
                        else:
                            doc_meta["year"] = int(doc_meta["year"])
                    except (ValueError, TypeError):
                        doc_meta["year"] = None
                
                # Clean risk_score field
                if "risk_score" in doc_meta:
                    try:
                        if doc_meta["risk_score"] == "Not available" or doc_meta["risk_score"] is None:
                            doc_meta["risk_score"] = None
                        else:
                            doc_meta["risk_score"] = float(doc_meta["risk_score"])
                    except (ValueError, TypeError):
                        doc_meta["risk_score"] = None
                
                # Clean other string fields
                for str_field in ["doc_id", "doc_title", "doc_type", "sub_type", "version", "jurisdiction", "category", "party", "effective_date", "published_date", "entity"]:
                    if str_field in doc_meta:
                        if doc_meta[str_field] == "Not available":
                            doc_meta[str_field] = ""
                        else:
                            doc_meta[str_field] = str(doc_meta[str_field]) if doc_meta[str_field] is not None else ""
            
            return sanitized
        
        # Sanitize all chunks
        sanitized_chunks = [sanitize_chunk(chunk) for chunk in chunks]
        
        logger.info(f"✅ Sanitized {len(sanitized_chunks)} chunks (removed 'Not available' values)")
        
        # DELETE old chunks for this version
        delete_result = db.chunks.delete_many({"file_version_id": file_version_id})
        if delete_result.deleted_count > 0:
            logger.info(f"Deleted {delete_result.deleted_count} old chunks for version {file_version_id}")
        
        # Delete from LanceDB as well
        try:
            delete_chunks_by_version(file_version_id)
        except Exception as e:
            logger.warning(f"⚠️  Warning deleting from LanceDB: {e}")

        # Insert sanitized chunks into MongoDB
        if sanitized_chunks:
            db.chunks.insert_many(sanitized_chunks, ordered=False)
            logger.info(f"✅ Stored {len(sanitized_chunks)} sanitized chunks in MongoDB for version {file_version_id}")
        
        # Insert embeddings into LanceDB (only chunks with embeddings)
        chunks_with_embeddings = [c for c in sanitized_chunks if c.get("embedding") is not None]
        if chunks_with_embeddings:
            logger.info(f"Syncing {len(chunks_with_embeddings)} chunks with embeddings to LanceDB...")
            try:
                lance_count = insert_chunk_embeddings(chunks_with_embeddings)
                logger.info(f"✅ Stored {lance_count} chunk embeddings in LanceDB")
            except Exception as e:
                logger.error(f"❌ Error inserting into LanceDB: {e}", exc_info=True)
                # Don't raise - continue without LanceDB sync
        else:
            logger.info("ℹ️  No chunks with embeddings to sync to LanceDB (will be generated during sync)")
    
    except Exception as e:
        logger.error(f"❌ Error storing chunks in MongoDB: {e}", exc_info=True)
        raise


def save_chunks_to_json(chunks: List[Dict[str, Any]], output_path: str) -> None:
    """
    Save chunks with metadata to a JSON file.
    
    Args:
        chunks: List of chunks with metadata
        output_path: Path to save the JSON file
    """
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Saved {len(chunks)} chunks to {output_path}")


def get_chunks_for_version(file_version_id: str, active_only: bool = True) -> List[Dict[str, Any]]:
    """
    Retrieve chunks for a specific file version from MongoDB.
    
    Args:
        file_version_id: File version ID
        active_only: If True, only return active chunks
        
    Returns:
        List of chunk documents
    """
    query = {"file_version_id": file_version_id}
    if active_only:
        query["is_active"] = True
    
    chunks = list(db.chunks.find(query).sort("chunk_index", 1))
    return chunks


def get_chunks_for_document(doc_id: str, active_only: bool = True) -> List[Dict[str, Any]]:
    """
    Retrieve all chunks for a document across all versions.
    
    Args:
        doc_id: Document ID
        active_only: If True, only return active chunks
        
    Returns:
        List of chunk documents
    """
    query = {"doc_id": doc_id}
    if active_only:
        query["is_active"] = True
    
    chunks = list(db.chunks.find(query).sort([("file_version_id", 1), ("chunk_index", 1)]))
    return chunks


def get_chunks_for_dataroom(dataroom_id: str, active_only: bool = True) -> List[Dict[str, Any]]:
    """
    Retrieve all chunks for a data room.
    
    Args:
        dataroom_id: Data room ID (project_id)
        active_only: If True, only return active chunks
        
    Returns:
        List of chunk documents
    """
    query = {"dataroom_id": dataroom_id}
    if active_only:
        query["is_active"] = True
    
    chunks = list(db.chunks.find(query).sort([("doc_id", 1), ("chunk_index", 1)]))
    return chunks


def search_chunks_by_text(
    dataroom_id: str,
    search_text: str,
    limit: int = 10,
    active_only: bool = True
) -> List[Dict[str, Any]]:
    """
    Search chunks by text content (searches both text and normalized_text).
    
    Args:
        dataroom_id: Data room ID to search within
        search_text: Text to search for
        limit: Maximum number of results
        active_only: If True, only search active chunks
        
    Returns:
        List of matching chunk documents
    """
    query = {
        "dataroom_id": dataroom_id,
        "$or": [
            {"text": {"$regex": search_text, "$options": "i"}},
            {"normalized_text": {"$regex": normalize_text(search_text), "$options": "i"}}
        ]
    }
    if active_only:
        query["is_active"] = True
    
    chunks = list(db.chunks.find(query).limit(limit))
    return chunks


def search_chunks_by_section(
    dataroom_id: str,
    section_path: str,
    active_only: bool = True
) -> List[Dict[str, Any]]:
    """
    Search chunks by section path.
    
    Args:
        dataroom_id: Data room ID to search within
        section_path: Section path to search for (e.g., "Chapter 1 > Section 1.1")
        active_only: If True, only search active chunks
        
    Returns:
        List of matching chunk documents
    """
    query = {
        "dataroom_id": dataroom_id,
        "section_path": {"$regex": section_path, "$options": "i"}
    }
    if active_only:
        query["is_active"] = True
    
    chunks = list(db.chunks.find(query).sort("chunk_index", 1))
    return chunks


def update_chunk_embedding(chunk_id: str, embedding: List[float]) -> bool:
    """
    Update the embedding for a specific chunk.
    
    Args:
        chunk_id: Chunk ID
        embedding: Embedding vector
        
    Returns:
        True if successful, False otherwise
    """
    try:
        result = db.chunks.update_one(
            {"_id": chunk_id},
            {
                "$set": {
                    "embedding": embedding,
                    "updated_at": datetime.now(timezone.utc).isoformat()
                }
            }
        )
        return result.modified_count > 0
    except Exception as e:
        logger.error(f"Error updating chunk embedding: {e}")
        return False


def batch_update_embeddings(chunk_embeddings: Dict[str, List[float]]) -> int:
    """
    Batch update embeddings for multiple chunks.
    
    Args:
        chunk_embeddings: Dict mapping chunk_id to embedding vector
        
    Returns:
        Number of chunks updated
    """
    updated_count = 0
    now_iso = datetime.now(timezone.utc).isoformat()
    
    try:
        for chunk_id, embedding in chunk_embeddings.items():
            result = db.chunks.update_one(
                {"_id": chunk_id},
                {
                    "$set": {
                        "embedding": embedding,
                        "updated_at": now_iso
                    }
                }
            )
            if result.modified_count > 0:
                updated_count += 1
        
        logger.info(f"Updated embeddings for {updated_count} chunks")
    except Exception as e:
        logger.error(f"Error batch updating embeddings: {e}")
    
    return updated_count