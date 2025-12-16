# app/api/routes/user.py
from fastapi import APIRouter, HTTPException, Query, status, Body
from fastapi.responses import StreamingResponse
from typing import Optional, List, Dict, Any
import httpx
import os
import logging
import json
import asyncio
import re
from datetime import datetime, timezone
import time

# Import retriever functions for internal calls
from app.retriever.hybrid_client import HybridClient
from app.retriever.agent_retriever import AgentRetriever
from app.retriever.models import QueryRequest, QueryResponse
from app.retriever.chunking_integration import get_integration
from app.retriever.structured_extractor import get_structured_extractor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/USER", tags=["USER"])

# Internal retriever clients (singletons)
_hybrid_client = None
_agent_retriever = None
_chunking_integration = None

def get_hybrid_client():
    """Get or create hybrid client singleton."""
    global _hybrid_client
    if _hybrid_client is None:
        _hybrid_client = HybridClient()
    return _hybrid_client

def get_agent_retriever():
    """Get or create agent retriever singleton."""
    global _agent_retriever
    if _agent_retriever is None:
        _agent_retriever = AgentRetriever(get_hybrid_client())
    return _agent_retriever

def get_chunking_integration():
    """Get or create chunking integration singleton."""
    global _chunking_integration
    if _chunking_integration is None:
        _chunking_integration = get_integration(client=get_hybrid_client(), auth_token=None)
    return _chunking_integration


def is_financial_extraction_query(query: str) -> bool:
    """
    Detect if query is asking for structured financial data extraction.
    
    Examples:
    - "What is the revenue?"
    - "What is EBITDA?"
    - "Extract revenue and profit"
    """
    if not query:
        return False
    
    query_lower = query.lower()
    
    # Financial field patterns
    financial_patterns = [
        r"what is (the )?(revenue|ebitda|cash flow|profit|income|assets|liabilities)",
        r"(revenue|ebitda|cash flow|profit|income|assets|liabilities) (is|was|mentioned|shown)",
        r"extract (revenue|ebitda|cash flow|profit|income|assets|liabilities)",
        r"find (the )?(revenue|ebitda|cash flow|profit|income|assets|liabilities)",
        r"show (me )?(the )?(revenue|ebitda|cash flow|profit|income|assets|liabilities)",
    ]
    
    for pattern in financial_patterns:
        if re.search(pattern, query_lower):
            return True
    
    return False


@router.post("/query-response")
async def query_response(
    query: str = Body(..., description="User's search query"),
    projectid: str = Body(..., description="Project ID"),
    fileid: Optional[str] = Body(None, description="Single file ID to search"),
    user_id: Optional[str] = Body(None, description="User ID"),
    max_results: int = Body(10, description="Maximum number of results"),
    use_agent: bool = Body(True, description="Use intelligent agent for query routing"),
):
    """POST streaming endpoint with 5-second processing messages."""
    
    logger.info(f"=== QUERY START === query={query[:50]}, project={projectid}, file={fileid}")
    
    try:
        # Log query (non-blocking)
        log_payload = {"query": query, "projectid": projectid, "user_id": user_id}
        if fileid:
            log_payload["fileid"] = fileid
        asyncio.create_task(_log_user_query({k: v for k, v in log_payload.items() if v is not None}))
        
        # Get document name(s) first
        document_name = "documents"
        try:
            from app.db.mongo import db
            if fileid:
                file_doc = db.files.find_one({"_id": fileid}, {"filename": 1})
                if file_doc:
                    document_name = file_doc.get("filename", fileid)
            else:
                file_docs = list(db.files.find({"project_id": projectid}, {"filename": 1}).limit(3))
                if file_docs:
                    names = [doc.get("filename", "document") for doc in file_docs]
                    if len(names) == 1:
                        document_name = names[0]
                    else:
                        document_name = f"{names[0]} and {len(file_docs)-1} other files"
        except Exception as e:
            logger.warning(f"Failed to get document name: {e}")
        
        logger.info(f"[DOC] Processing: {document_name}")
        
        async def generate_stream():
            """Async generator for SSE streaming"""
            
            # Send initial connection event immediately
            init_event = {
                "type": "init",
                "project_id": projectid,
                "file_id": fileid,
                "message": "Connection established"
            }
            yield f"data: {json.dumps(init_event)}\n\n"
            logger.info("[STREAM] Sent init event")
            
            # Shared state for background task
            result_data = None
            error_msg = None
            task_done = False
            task_lock = asyncio.Lock()
            
            async def do_retrieval():
                """Background retrieval task"""
                nonlocal result_data, error_msg, task_done
                
                try:
                    hybrid_client = get_hybrid_client()
                    from app.db.mongo import db
                    
                    # Check if this is a financial extraction query
                    is_financial_query = is_financial_extraction_query(query)
                    
                    if is_financial_query:
                        # Use structured extractor for financial field extraction
                        logger.info(f"[STRUCTURED] Detected financial extraction query: {query}")
                        
                        # First, retrieve chunks using hybrid search
                        if fileid:
                            search_results = await asyncio.to_thread(
                                hybrid_client.search_chunks,
                                query=query,
                                projectid=projectid,
                                fileid=fileid,
                                max_results=max_results * 2  # Get more chunks for extraction
                            )
                        else:
                            search_results = await asyncio.to_thread(
                                hybrid_client.search_chunks,
                                query=query,
                                projectid=projectid,
                                fileid=None,
                                max_results=max_results * 2
                            )
                        
                        # Extract structured fields
                        extractor = get_structured_extractor()
                        structured_results = await asyncio.to_thread(
                            extractor.extract_fields,
                            query=query,
                            chunks=search_results,
                            fields=None,  # Auto-detect from query
                            projectid=projectid,
                            fileid=fileid,
                            top_k_per_field=10,
                            diversity_random=2
                        )
                        
                        # Convert structured results to response format
                        chunks = []
                        inference_parts = []
                        
                        for field_name, field_candidates in structured_results.items():
                            if field_candidates:
                                # Get top candidate
                                top_candidate = field_candidates[0]
                                inference_parts.append(f"{field_name}: {top_candidate['value']}")
                                
                                # Add all candidates as chunks (for citations)
                                for candidate in field_candidates[:5]:  # Top 5 per field
                                    chunks.append({
                                        "chunk_ref": candidate.get("chunk_ref", ""),
                                        "text": candidate.get("text_snippet", ""),
                                        "fileid": candidate.get("doc_id", fileid),
                                        "page_range": [candidate.get("page", 0), candidate.get("page", 0)],
                                        "object_type": candidate.get("object_type", "narrative"),
                                        "metadata": candidate.get("metadata", {}),
                                        "score": candidate.get("score", 0.0),
                                        "extracted_value": candidate.get("value"),
                                        "extracted_field": field_name
                                    })
                        
                        summary = "\n".join(inference_parts) if inference_parts else "No financial data extracted."
                        
                        # Fetch file names
                        file_name_map = {}
                        if chunks:
                            unique_file_ids = list(set(c.get("fileid") for c in chunks if c.get("fileid")))
                            if unique_file_ids:
                                try:
                                    file_docs = db.files.find({"_id": {"$in": unique_file_ids}}, {"_id": 1, "filename": 1})
                                    file_name_map = {doc["_id"]: doc.get("filename", doc["_id"]) for doc in file_docs}
                                    for chunk in chunks:
                                        if chunk.get("fileid") in file_name_map:
                                            chunk["filename"] = file_name_map[chunk["fileid"]]
                                except:
                                    pass
                        
                        async with task_lock:
                            result_data = {
                                "chunks": chunks,
                                "summary": summary,
                                "structured_extraction": structured_results  # Include raw structured data
                            }
                        
                        logger.info(f"[STRUCTURED] Extracted {len(structured_results)} fields")
                        
                        # 🔍 DETAILED DEBUG LOGGING FOR USER
                        logger.info(f"🔍 [DEBUG] Structured extraction summary for query: '{query}'")
                        logger.info(f"   Project: {projectid}, File: {fileid or 'ALL'}")
                        logger.info(f"   Fields extracted: {list(structured_results.keys())}")
                        
                        for field_name, field_candidates in structured_results.items():
                            logger.info(f"   📋 Field: {field_name}")
                            if field_candidates:
                                top_candidate = field_candidates[0]
                                logger.info(f"      ✅ Selected value: '{top_candidate['value']}'")
                                logger.info(f"      📊 Confidence score: {top_candidate.get('score', 0):.4f}")
                                logger.info(f"      📄 Page: {top_candidate.get('page', 'N/A')}")
                                logger.info(f"      📝 Context snippet: {top_candidate.get('text_snippet', '')[:200]}")
                                
                                if len(field_candidates) > 1:
                                    logger.info(f"      🔢 Alternative candidates ({len(field_candidates)-1}):")
                                    for i, alt in enumerate(field_candidates[1:4], 2):  # Show top 3 alternatives
                                        logger.info(f"         {i}. '{alt['value']}' (score: {alt.get('score', 0):.4f})")
                            else:
                                logger.warning(f"      ⚠️  No candidates found for '{field_name}'")
                        
                        logger.info(f"   📦 Total chunks with extracted values: {len(chunks)}")
                    
                    elif fileid:
                        # Single file query (regular retrieval)
                        results = await asyncio.to_thread(
                            hybrid_client.search_chunks,
                            query=query,
                            projectid=projectid,
                            fileid=fileid,
                            max_results=max_results
                        )
                        
                        # Fetch file names
                        file_name_map = {}
                        if results:
                            unique_file_ids = list(set(chunk.fileid for chunk in results if chunk.fileid))
                            if unique_file_ids:
                                try:
                                    file_docs = db.files.find({"_id": {"$in": unique_file_ids}}, {"_id": 1, "filename": 1})
                                    file_name_map = {doc["_id"]: doc.get("filename", doc["_id"]) for doc in file_docs}
                                    for chunk in results:
                                        if chunk.fileid in file_name_map:
                                            chunk.filename = file_name_map[chunk.fileid]
                                except:
                                    pass
                        
                        # Generate summary
                        summary = None
                        if results:
                            try:
                                from app.retriever.summarizer import get_summarizer
                                summarizer = get_summarizer()
                                if summarizer:
                                    summary_result = await asyncio.to_thread(
                                        summarizer.summarize_chunks,
                                        chunks=results,
                                        query=query,
                                        projectid=projectid,
                                        max_chunks_to_summarize=4
                                    )
                                    if summary_result and isinstance(summary_result, dict):
                                        summary = summary_result.get("summary")
                            except Exception as e:
                                logger.error(f"Summary error: {e}")
                        
                        if not summary:
                            summary = f"Found {len(results)} relevant chunks."
                        
                        # Convert to dicts
                        chunks_list = [{
                            "chunk_ref": ch.chunk_ref,
                            "text": ch.text,
                            "fileid": ch.fileid,
                            "filename": getattr(ch, 'filename', None),
                            "file_version_id": ch.file_version_id,
                            "score": ch.score,
                            "section_path": ch.section_path,
                            "object_type": ch.object_type,
                            "page_range": ch.page_range,
                            "caption": ch.caption,
                            "metadata": ch.metadata
                        } for ch in results]
                        
                        async with task_lock:
                            result_data = {"chunks": chunks_list, "summary": summary}
                        
                    elif use_agent:
                        # Global with agent
                        agent_retriever = get_agent_retriever()
                        available_fileids = agent_retriever._get_available_fileids(projectid)
                        
                        # Fetch file names
                        file_name_map = {}
                        try:
                            file_docs = db.files.find({"project_id": projectid}, {"_id": 1, "filename": 1})
                            for doc in file_docs:
                                fid = doc.get("_id")
                                if fid:
                                    file_name_map[str(fid)] = doc.get("filename", str(fid))
                        except:
                            pass
                        
                        result = await asyncio.to_thread(
                            agent_retriever.retrieve,
                            query=query,
                            projectid=projectid,
                            available_fileids=available_fileids,
                            max_results_per_file=max_results,
                            max_results_global=max_results,
                            file_id_to_name=file_name_map
                        )
                        
                        # Extract chunks
                        chunks = []
                        if isinstance(result.get("results"), list):
                            chunks = result.get("results", [])
                        elif isinstance(result.get("results"), dict):
                            for fc in result.get("results", {}).values():
                                chunks.extend(fc)
                        
                        # Extract summary
                        summaries = result.get("summaries")
                        if isinstance(summaries, str):
                            summary = summaries
                        elif isinstance(summaries, dict):
                            summary = "\n\n".join(v for v in summaries.values() if isinstance(v, str))
                        else:
                            summary = None
                        
                        if not summary and chunks:
                            try:
                                from app.retriever.summarizer import get_summarizer
                                summarizer = get_summarizer()
                                if summarizer:
                                    summary_result = await asyncio.to_thread(
                                        summarizer.summarize_chunks,
                                        chunks=chunks,
                                        query=query,
                                        projectid=projectid,
                                        max_chunks_to_summarize=15,
                                        file_id_to_name=file_name_map
                                    )
                                    if summary_result and isinstance(summary_result, dict):
                                        summary = summary_result.get("summary")
                            except Exception as e:
                                logger.error(f"Summary error: {e}")
                        
                        if not summary:
                            summary = f"Found {len(chunks)} relevant chunks."
                        
                        async with task_lock:
                            result_data = {"chunks": chunks, "summary": summary}
                        
                    else:
                        # Global without agent
                        results = await asyncio.to_thread(
                            hybrid_client.search_chunks,
                            query=query,
                            projectid=projectid,
                            fileid=None,
                            max_results=max_results
                        )
                        
                        # Fetch file names
                        file_name_map = {}
                        if results:
                            unique_file_ids = list(set(chunk.fileid for chunk in results if chunk.fileid))
                            if unique_file_ids:
                                try:
                                    file_docs = db.files.find({"_id": {"$in": unique_file_ids}}, {"_id": 1, "filename": 1})
                                    file_name_map = {doc["_id"]: doc.get("filename", doc["_id"]) for doc in file_docs}
                                    for chunk in results:
                                        if chunk.fileid in file_name_map:
                                            chunk.filename = file_name_map[chunk.fileid]
                                except:
                                    pass
                        
                        # Generate summary
                        summary = None
                        if results:
                            try:
                                from app.retriever.summarizer import get_summarizer
                                summarizer = get_summarizer()
                                if summarizer:
                                    summary_result = await asyncio.to_thread(
                                        summarizer.summarize_chunks,
                                        chunks=results,
                                        query=query,
                                        projectid=projectid,
                                        max_chunks_to_summarize=15
                                    )
                                    if summary_result and isinstance(summary_result, dict):
                                        summary = summary_result.get("summary")
                            except Exception as e:
                                logger.error(f"Summary error: {e}")
                        
                        if not summary:
                            summary = f"Found {len(results)} relevant chunks."
                        
                        # Convert to dicts
                        chunks_list = [{
                            "chunk_ref": ch.chunk_ref,
                            "text": ch.text,
                            "fileid": ch.fileid,
                            "filename": getattr(ch, 'filename', None),
                            "file_version_id": ch.file_version_id,
                            "score": ch.score,
                            "section_path": ch.section_path,
                            "object_type": ch.object_type,
                            "page_range": ch.page_range,
                            "caption": ch.caption,
                            "metadata": ch.metadata
                        } for ch in results]
                        
                        async with task_lock:
                            result_data = {"chunks": chunks_list, "summary": summary}
                    
                    logger.info("[TASK] Retrieval completed successfully")
                    
                except Exception as e:
                    logger.error(f"[ERROR] Retrieval failed: {e}", exc_info=True)
                    async with task_lock:
                        error_msg = str(e)
                
                finally:
                    nonlocal task_done
                    task_done = True
            
            # Start the background task
            retrieval_task = asyncio.create_task(do_retrieval())
            logger.info("[STREAM] Started retrieval task")
            
            # Send processing messages every 5 seconds until task is done
            start_time = time.time()
            message_count = 0
            
            while not task_done:
                await asyncio.sleep(5)  # Wait 5 seconds
                
                # Check if task completed during sleep
                if task_done:
                    break
                
                message_count += 1
                elapsed = int(time.time() - start_time)
                
                # Send processing message
                processing_msg = {
                    "type": "current_status",
                    "current_status_number": message_count,
                    "stage": "processing",
                    "message": f"Processing document: {document_name}",
                    "filename": document_name,
                    "elapsed_total_seconds": elapsed
                }
                
                yield f"data: {json.dumps(processing_msg)}\n\n"
                logger.info(f"[PROCESSING] Sent message #{message_count}: {document_name} ({elapsed}s)")
            
            # Wait for task to fully complete
            try:
                await retrieval_task
            except Exception as e:
                logger.error(f"Task error during await: {e}")
                if not error_msg:
                    async with task_lock:
                        error_msg = str(e)
            
            # Send final response
            async with task_lock:
                if error_msg:
                    error_event = {"type": "error", "message": error_msg}
                    yield f"data: {json.dumps(error_event)}\n\n"
                    logger.error(f"[ERROR] Sent error: {error_msg}")
                else:
                    # Build final response
                    data = result_data or {"chunks": [], "summary": "No results found."}
                    chunks = data.get("chunks", [])
                    summary = data.get("summary", "No summary available.")
                    
                    # Collect fileids
                    collected_fileids = set()
                    for chunk in chunks:
                        fid = chunk.get("fileid") if isinstance(chunk, dict) else getattr(chunk, "fileid", None)
                        if fid:
                            collected_fileids.add(fid)
                    
                    final_response = _build_final_response(
                        query=query,
                        projectid=projectid,
                        fileid=fileid,
                        collected_fileids=collected_fileids,
                        inference=[summary] if summary else [],
                        chunks=chunks
                    )
                    yield f"data: {json.dumps(final_response)}\n\n"
                    logger.info("[SUCCESS] Sent final response")
            
            logger.info("[STREAM] Generator finished")
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "Content-Type": "text/event-stream"
            }
        )
        
    except Exception as e:
        logger.error(f"[ERROR] query-response endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process query: {str(e)}"
        )
def _build_file_final_response(
    query: str,
    projectid: str,
    fileid: Optional[str],
    file_result: Dict[str, Any]
) -> Dict[str, Any]:
    """Build the final response for a single file in file-specific mode."""
    inference_text = file_result.get("summary") or "No inference generated."
    chunks = file_result.get("chunks", [])
    
    chunks_list = []
    file_id_to_name = {}
    for chunk in chunks:
        if hasattr(chunk, '__dict__'):
            chunk_dict = {
                "chunk_ref": getattr(chunk, 'chunk_ref', None),
                "text": getattr(chunk, 'text', ''),
                "fileid": getattr(chunk, 'fileid', fileid),
                "filename": getattr(chunk, 'filename', None),
                "section_path": getattr(chunk, 'section_path', []),
                "object_type": getattr(chunk, 'object_type', None),
                "page_range": getattr(chunk, 'page_range', None),
                "caption": getattr(chunk, 'caption', None),
                "metadata": getattr(chunk, 'metadata', {})
            }
        else:
            chunk_dict = chunk.copy() if isinstance(chunk, dict) else chunk
            chunk_dict.pop("score", None)
        
        chunk_fileid = chunk_dict.get("fileid")
        chunk_filename = chunk_dict.get("filename")
        if chunk_fileid and chunk_filename:
            file_id_to_name[chunk_fileid] = chunk_filename
        
        chunks_list.append(chunk_dict)
    
    if fileid and file_result.get("filename"):
        file_id_to_name[fileid] = file_result.get("filename")
    
    inference_html = _format_inference_html(inference_text, file_id_to_name)
    citations = _format_citations_html(chunks_list, file_id_to_name)
    
    return {
        "type": "final_response",
        "query": query,
        "projectid": projectid,
        "fileid": fileid,
        "filename": file_result.get("filename"),
        "inference": inference_html,
        "citations": citations
    }


def _get_chunk_attr(chunk, attr, default=None):
    """Get attribute from chunk whether it's a dict or object."""
    if isinstance(chunk, dict):
        return chunk.get(attr, default)
    else:
        return getattr(chunk, attr, default)


def _build_final_response(
    query: str,
    projectid: str,
    fileid: Optional[str],
    collected_fileids: set,
    inference: List[str],
    chunks: List[Any]
) -> Dict[str, Any]:
    """Build the final response with inference, citations, and metadata."""
    inference_text = inference[0] if inference else "No inference generated."
    
    file_id_to_name = {}
    for chunk in chunks:
        chunk_fileid = _get_chunk_attr(chunk, "fileid")
        chunk_filename = _get_chunk_attr(chunk, "filename")
        if chunk_fileid and chunk_filename:
            file_id_to_name[chunk_fileid] = chunk_filename
    
    inference_html = _format_inference_html(inference_text, file_id_to_name)
    
    response_filename = None
    if fileid:
        response_fileid = fileid
        for chunk in chunks:
            if _get_chunk_attr(chunk, "fileid") == fileid:
                response_filename = _get_chunk_attr(chunk, "filename")
                if response_filename:
                    break
    elif collected_fileids:
        if len(collected_fileids) == 1:
            response_fileid = list(collected_fileids)[0]
            for chunk in chunks:
                if _get_chunk_attr(chunk, "fileid") == response_fileid:
                    response_filename = _get_chunk_attr(chunk, "filename")
                    if response_filename:
                        break
        else:
            response_fileid = list(collected_fileids)
            response_filename = []
            for fid in response_fileid:
                for chunk in chunks:
                    if _get_chunk_attr(chunk, "fileid") == fid:
                        filename = _get_chunk_attr(chunk, "filename")
                        if filename and filename not in response_filename:
                            response_filename.append(filename)
                        break
    else:
        response_fileid = None
        response_filename = None
    
    citations = _format_citations_html(chunks, file_id_to_name)
    
    result = {
        "type": "final_response",
        "query": query,
        "projectid": projectid,
        "fileid": response_fileid,
        "inference": inference_html,
        "citations": citations
    }
    
    if response_filename:
        result["filename"] = response_filename
    
    return result


async def _log_user_query(log_payload: Dict[str, Any]) -> None:
    """Log user query (non-blocking)."""
    try:
        from app.retriever.models import UserQueryLog
        log_entry = UserQueryLog(**log_payload)
        logger.info(f"[USER_QUERY] {log_entry.model_dump()}")
    except Exception as e:
        logger.warning(f"Failed to log user query: {e}")


async def _log_user_response(log_payload: Dict[str, Any]) -> None:
    """Log user response (non-blocking)."""
    try:
        from app.retriever.models import UserResponseLog
        log_entry = UserResponseLog(**log_payload)
        logger.info(f"[USER_RESPONSE] {log_entry.model_dump()}")
    except Exception as e:
        logger.warning(f"Failed to log user response: {e}")


def _format_inference_html(inference_text: str, file_id_to_name: Dict[str, str] = None) -> str:
    """Format inference text as HTML with proper paragraphs and lists."""
    if not inference_text:
        return "<p>No inference generated.</p>"
    
    # Remove inline citations (e.g., "(Citation: Doc=..., Page=...)")
    citation_pattern = r'\(Citation:\s*Doc=[^,]+,\s*Page=\d+\)'
    inference_text = re.sub(citation_pattern, '', inference_text, flags=re.IGNORECASE)
    
    # Clean up extra spaces and punctuation left after removing citations
    inference_text = re.sub(r'\s+', ' ', inference_text)  # Multiple spaces to single
    inference_text = re.sub(r'\s+([.,;:])', r'\1', inference_text)  # Space before punctuation
    inference_text = re.sub(r'([.,;:])\s*([.,;:])', r'\1', inference_text)  # Double punctuation
    inference_text = inference_text.strip()
    
    # Replace file IDs with file names if mapping provided
    if file_id_to_name:
        for file_id, file_name in file_id_to_name.items():
            inference_text = inference_text.replace(file_id, file_name)
    
    # Convert markdown-style formatting to HTML
    lines = inference_text.split('\n')
    html_parts = []
    in_list = False
    
    for line in lines:
        line = line.strip()
        if not line:
            if in_list:
                html_parts.append('</ul>')
                in_list = False
            continue
        
        # Check for list items
        if line.startswith('- ') or line.startswith('* '):
            if not in_list:
                html_parts.append('<ul>')
                in_list = True
            html_parts.append(f'<li>{line[2:]}</li>')
        elif line.startswith('• '):
            if not in_list:
                html_parts.append('<ul>')
                in_list = True
            html_parts.append(f'<li>{line[2:]}</li>')
        else:
            if in_list:
                html_parts.append('</ul>')
                in_list = False
            # Convert **bold** to <strong>
            line = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', line)
            html_parts.append(f'<p>{line}</p>')
    
    if in_list:
        html_parts.append('</ul>')
    
    return '\n'.join(html_parts)


def _format_citations_html(chunks: List[Any], file_id_to_name: Dict[str, str] = None) -> List[Dict[str, Any]]:
    """Format chunks as citation objects for the frontend."""
    citations = []
    seen_refs = set()
    
    # Build file_id_to_name mapping from chunks if not provided
    if file_id_to_name is None:
        file_id_to_name = {}
        for chunk in chunks:
            chunk_fileid = _get_chunk_attr(chunk, "fileid")
            chunk_filename = _get_chunk_attr(chunk, "filename")
            if chunk_fileid and chunk_filename and chunk_filename != chunk_fileid:
                file_id_to_name[chunk_fileid] = chunk_filename
    
    for chunk in chunks:
        chunk_ref = _get_chunk_attr(chunk, "chunk_ref")
        if chunk_ref and chunk_ref in seen_refs:
            continue
        if chunk_ref:
            seen_refs.add(chunk_ref)
        
        # Get page range
        page_range = _get_chunk_attr(chunk, "page_range")
        if page_range:
            if isinstance(page_range, list) and len(page_range) >= 1:
                page_start = page_range[0]
                page_end = page_range[1] if len(page_range) > 1 else page_start
                page_str = f"Page {page_start}" if page_start == page_end else f"Pages {page_start}-{page_end}"
            else:
                page_str = f"Page {page_range}"
        else:
            page_str = "Page 1"
        
        # Get fileid and properly map to filename
        fileid = _get_chunk_attr(chunk, "fileid")
        filename = _get_chunk_attr(chunk, "filename")
        
        # If filename is not set or same as fileid, try to get from mapping
        if not filename or filename == fileid:
            if fileid and fileid in file_id_to_name:
                filename = file_id_to_name[fileid]
            elif fileid:
                filename = fileid  # Fallback to fileid if no mapping
            else:
                filename = "Document"
        
        text = _get_chunk_attr(chunk, "text", "")
        section_path = _get_chunk_attr(chunk, "section_path", [])
        
        citation = {
            "filename": filename,
            "fileid": fileid,
            "page": page_str,
            "section": " > ".join(section_path) if section_path else None,
            "text_preview": (text[:200] + "...") if len(text) > 200 else text
        }
        citations.append(citation)
    
    return citations
