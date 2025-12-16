

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
import lancedb
from lancedb.table import Table
import pyarrow as pa
import numpy as np
import json

logger = logging.getLogger(__name__)

# LanceDB configuration
LANCEDB_URI = os.getenv("LANCEDB_URI", "/app/lancedb_data")
CHUNKS_TABLE_NAME = "chunk_embeddings"

# Singleton connection
_db = None


def get_lancedb() -> lancedb.DBConnection:
    """
    Get or create LanceDB connection (singleton pattern).
    
    Returns:
        LanceDB connection instance
    """
    global _db
    if _db is None:
        logger.info(f"Connecting to LanceDB at: {LANCEDB_URI}")
        _db = lancedb.connect(LANCEDB_URI)
        logger.info("LanceDB connection established")
    return _db


def get_chunks_table(create_if_not_exists: bool = True) -> Optional[Table]:
    """
    Get the chunks embeddings table with updated metadata structure.
    
    Args:
        create_if_not_exists: If True, create table if it doesn't exist
        
    Returns:
        LanceDB table or None if not exists and create_if_not_exists=False
    """
    db = get_lancedb()
    
    # Check if table exists
    if CHUNKS_TABLE_NAME in db.table_names():
        return db.open_table(CHUNKS_TABLE_NAME)
    
    if create_if_not_exists:
        logger.info(f"Creating chunks table: {CHUNKS_TABLE_NAME}")
        # Create table with extended schema
        schema = pa.schema([
            pa.field("_id", pa.string()),
            pa.field("chunk_id", pa.string()),
            pa.field("seq_id", pa.int64()),
            pa.field("doc_id", pa.string()),
            pa.field("fileid", pa.string()),
            pa.field("dataroom_id", pa.string()),
            pa.field("file_version_id", pa.string()),
            pa.field("page_number", pa.int32()),
            pa.field("page_range", pa.list_(pa.int32())),
            pa.field("section_path", pa.string()),
            pa.field("heading_context", pa.list_(pa.string())),
            pa.field("block_type", pa.string()),
            pa.field("chunk_index", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("normalized_text", pa.string()),
            pa.field("embedding", pa.list_(pa.float32(), 384)),  # bge-small-en-v1.5 dimension
            pa.field("char_count", pa.int32()),
            pa.field("token_count", pa.int32()),
            pa.field("is_active", pa.bool_()),
            pa.field("document_metadata", pa.struct([
                pa.field("doc_id", pa.string()),
                pa.field("doc_title", pa.string()),
                pa.field("doc_type", pa.string()),
                pa.field("sub_type", pa.string()),
                pa.field("year", pa.int32()),
                pa.field("version", pa.string()),
                pa.field("jurisdiction", pa.string()),
                pa.field("category", pa.string()),
                pa.field("party", pa.string()),
                pa.field("effective_date", pa.string()),
                pa.field("published_date", pa.string()),
                pa.field("entity", pa.string()),
                pa.field("risk_score", pa.float32())
            ])),
            pa.field("table_schema", pa.string()),  # Store as JSON string
            pa.field("figure_id", pa.string()),
            pa.field("created_at", pa.string()),
            pa.field("updated_at", pa.string()),
        ])
        
        # Create empty table with schema
        table = db.create_table(CHUNKS_TABLE_NAME, schema=schema, mode="overwrite")
        logger.info(f"Created table {CHUNKS_TABLE_NAME}")
        return table
    
    return None


def insert_chunk_embeddings(chunks: List[Dict[str, Any]]) -> int:
    """
    Insert chunk embeddings into LanceDB with strict data validation.
    Fixes: 'Not available' string -> None, ensures int32 fields are integers.
    
    Args:
        chunks: List of chunk dictionaries with embeddings
        
    Returns:
        Number of chunks inserted
    """
    if not chunks:
        logger.warning("No chunks to insert")
        return 0
    
    # Filter chunks that have embeddings
    chunks_with_embeddings = [
        chunk for chunk in chunks 
        if chunk.get("embedding") is not None
    ]
    
    if not chunks_with_embeddings:
        logger.warning("No chunks have embeddings")
        return 0
    
    # Helper to convert 'Not available' and invalid values to None
    def safe_int32(val, default=None):
        """Convert value to int32, handling 'Not available' and invalid values."""
        if val is None or val == "Not available" or val == "" or val == "N/A":
            return default
        try:
            return int(val)
        except (ValueError, TypeError):
            logger.warning(f"Could not convert '{val}' (type: {type(val).__name__}) to int, using default {default}")
            return default
    
    def safe_string(val):
        """Convert value to string, handling None and 'Not available'."""
        if val is None or val == "Not available" or val == "N/A":
            return ""
        return str(val).strip()
    
    def safe_list_of_ints(val, default=None):
        """Convert to list of ints, handling 'Not available' and invalid values."""
        if not val or val == "Not available":
            return default or [1, 1]
        if not isinstance(val, list):
            return default or [1, 1]
        try:
            return [int(x) if x != "Not available" else 1 for x in val]
        except (ValueError, TypeError):
            return default or [1, 1]
    
    def safe_list_of_strings(val):
        """Convert to list of strings."""
        if not val:
            return []
        if not isinstance(val, list):
            return []
        return [safe_string(x) for x in val if x]
    
    # Prepare data for LanceDB
    data = []
    for i, chunk in enumerate(chunks_with_embeddings):
        embedding = chunk.get("embedding")
        
        # Ensure embedding is the right format
        if isinstance(embedding, list):
            embedding = np.array(embedding, dtype=np.float32)
        elif isinstance(embedding, np.ndarray):
            embedding = embedding.astype(np.float32)
        else:
            logger.warning(f"Invalid embedding format for chunk {chunk.get('chunk_id')}")
            continue
        
        # Extract document metadata - DO THIS FIRST to validate
        raw_doc_metadata = chunk.get("document_metadata", {})
        if not isinstance(raw_doc_metadata, dict):
            raw_doc_metadata = {}
        
        # Validate all fields BEFORE building entry
        _id = safe_string(chunk.get("_id"))
        chunk_id = safe_string(chunk.get("chunk_id") or chunk.get("_id"))
        seq_id = safe_int32(chunk.get("seq_id"), 0)
        doc_id = safe_string(chunk.get("doc_id"))
        fileid = safe_string(chunk.get("fileid") or chunk.get("doc_id"))
        dataroom_id = safe_string(chunk.get("dataroom_id"))
        file_version_id = safe_string(chunk.get("file_version_id"))
        page_number = safe_int32(chunk.get("page_number"), 0)
        page_range = safe_list_of_ints(chunk.get("page_range"), [1, 1])
        section_path = safe_string(chunk.get("section_path", ""))
        heading_context = safe_list_of_strings(chunk.get("heading_context", []))
        block_type = safe_string(chunk.get("block_type", "text"))
        chunk_index = safe_int32(chunk.get("chunk_index"), 0)
        text = safe_string(chunk.get("text", ""))
        normalized_text = safe_string(chunk.get("normalized_text", ""))
        char_count = safe_int32(chunk.get("char_count"), 0)
        token_count = safe_int32(chunk.get("token_count"), 0)
        is_active = chunk.get("is_active", True) if isinstance(chunk.get("is_active"), bool) else True
        created_at = safe_string(chunk.get("created_at", ""))
        updated_at = safe_string(chunk.get("updated_at", ""))
        
        # Build document_metadata with validation
        doc_metadata = {
            "doc_id": safe_string(raw_doc_metadata.get("doc_id")),
            "doc_title": safe_string(raw_doc_metadata.get("doc_title")),
            "doc_type": safe_string(raw_doc_metadata.get("doc_type")),
            "sub_type": safe_string(raw_doc_metadata.get("sub_type")),
            "year": safe_int32(raw_doc_metadata.get("year")),
            "version": safe_string(raw_doc_metadata.get("version")),
            "jurisdiction": safe_string(raw_doc_metadata.get("jurisdiction")),
            "category": safe_string(raw_doc_metadata.get("category")),
            "party": safe_string(raw_doc_metadata.get("party")),
            "effective_date": safe_string(raw_doc_metadata.get("effective_date")),
            "published_date": safe_string(raw_doc_metadata.get("published_date")),
            "entity": safe_string(raw_doc_metadata.get("entity")),
            "risk_score": None
        }
        
        # Handle risk_score separately
        try:
            risk_score = raw_doc_metadata.get("risk_score")
            if risk_score and risk_score != "Not available" and risk_score != "N/A":
                doc_metadata["risk_score"] = float(risk_score)
        except (ValueError, TypeError):
            pass
        
        # Build entry
        entry = {
            "_id": _id,
            "chunk_id": chunk_id,
            "seq_id": seq_id,
            "doc_id": doc_id,
            "fileid": fileid,
            "dataroom_id": dataroom_id,
            "file_version_id": file_version_id,
            "page_number": page_number,
            "page_range": page_range,
            "section_path": section_path,
            "heading_context": heading_context,
            "block_type": block_type,
            "chunk_index": chunk_index,
            "text": text,
            "normalized_text": normalized_text,
            "embedding": embedding.tolist(),
            "char_count": char_count,
            "token_count": token_count,
            "is_active": is_active,
            "document_metadata": doc_metadata,
            "table_schema": json.dumps(chunk.get("table_schema")) if chunk.get("table_schema") else None,
            "figure_id": safe_string(chunk.get("figure_id")),
            "created_at": created_at,
            "updated_at": updated_at
        }
        
        # Log first chunk for debugging
        if i == 0:
            logger.debug(f"Sample chunk entry: {json.dumps({k: v for k, v in entry.items() if k != 'embedding'}, default=str)}")
        
        data.append(entry)
    
    if not data:
        logger.warning("No valid data to insert after validation")
        return 0
    
    try:
        table = get_chunks_table(create_if_not_exists=True)
        table.add(data)
        logger.info(f"✅ Inserted {len(data)} chunk embeddings into LanceDB")
        return len(data)
    except Exception as e:
        logger.error(f"❌ Error inserting embeddings into LanceDB: {e}", exc_info=True)
        # Log first chunk for debugging
        if data:
            logger.error(f"First chunk data: {json.dumps({k: v for k, v in data[0].items() if k != 'embedding'}, default=str)}")
        raise


def delete_chunks_by_version(file_version_id: str) -> int:
    """
    Delete all chunks for a specific file version.
    
    Args:
        file_version_id: File version ID
        
    Returns:
        Number of chunks deleted
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            logger.warning("Chunks table does not exist")
            return 0
        
        # LanceDB delete syntax
        result = table.delete(f"file_version_id = '{file_version_id}'")
        logger.info(f"Deleted chunks for version {file_version_id} from LanceDB")
        return result
    except Exception as e:
        logger.error(f"Error deleting chunks from LanceDB: {e}")
        return 0


def delete_chunks_by_doc(doc_id: str) -> int:
    """
    Delete all chunks for a specific document.
    
    Args:
        doc_id: Document ID
        
    Returns:
        Number of chunks deleted
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            logger.warning("Chunks table does not exist")
            return 0
        
        result = table.delete(f"doc_id = '{doc_id}'")
        logger.info(f"Deleted chunks for doc {doc_id} from LanceDB")
        return result
    except Exception as e:
        logger.error(f"Error deleting chunks from LanceDB: {e}")
        return 0


def delete_chunks_by_dataroom(dataroom_id: str) -> int:
    """
    Delete all chunks for a specific dataroom.
    
    Args:
        dataroom_id: Dataroom ID
        
    Returns:
        Number of chunks deleted
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            logger.warning("Chunks table does not exist")
            return 0
        
        result = table.delete(f"dataroom_id = '{dataroom_id}'")
        logger.info(f"Deleted chunks for dataroom {dataroom_id} from LanceDB")
        return result
    except Exception as e:
        logger.error(f"Error deleting chunks from LanceDB: {e}")
        return 0


def search_similar_chunks(
    query_embedding: List[float],
    dataroom_id: Optional[str] = None,
    doc_id: Optional[str] = None,
    limit: int = 10,
    metric: str = "cosine"
) -> List[Dict[str, Any]]:
    """
    Search for similar chunks using vector similarity.
    
    Args:
        query_embedding: Query embedding vector
        dataroom_id: Optional filter by dataroom
        doc_id: Optional filter by document
        limit: Maximum number of results
        metric: Distance metric (cosine, l2, dot)
        
    Returns:
        List of similar chunks with scores
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            logger.warning("Chunks table does not exist")
            return []
        
        # Convert embedding to numpy array
        query_vector = np.array(query_embedding, dtype=np.float32)
        
        # Build search query
        search_query = table.search(query_vector, vector_column_name="embedding")
        
        # Apply filters
        if dataroom_id:
            search_query = search_query.where(f"dataroom_id = '{dataroom_id}'")
        
        if doc_id:
            search_query = search_query.where(f"doc_id = '{doc_id}'")
        
        # Set metric and limit
        search_query = search_query.metric(metric).limit(limit)
        
        # Execute search
        results = search_query.to_list()
        
        # Deserialize table_schema if present
        for result in results:
            if result.get("table_schema") and isinstance(result["table_schema"], str):
                try:
                    result["table_schema"] = json.loads(result["table_schema"])
                except json.JSONDecodeError:
                    logger.warning(f"Failed to deserialize table_schema for chunk {result.get('chunk_id')}")
        
        logger.info(f"Found {len(results)} similar chunks")
        return results
    except Exception as e:
        logger.error(f"Error searching LanceDB: {e}")
        return []


def get_chunk_by_id(chunk_id: str) -> Optional[Dict[str, Any]]:
    """
    Get a specific chunk by ID.
    
    Args:
        chunk_id: Chunk ID
        
    Returns:
        Chunk data or None
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            return None
        
        results = table.search().where(f"chunk_id = '{chunk_id}'").limit(1).to_list()
        
        if results:
            result = results[0]
            # Deserialize table_schema if present
            if result.get("table_schema") and isinstance(result["table_schema"], str):
                try:
                    result["table_schema"] = json.loads(result["table_schema"])
                except json.JSONDecodeError:
                    logger.warning(f"Failed to deserialize table_schema for chunk {chunk_id}")
            return result
        return None
    except Exception as e:
        logger.error(f"Error getting chunk from LanceDB: {e}")
        return None


def count_chunks(
    dataroom_id: Optional[str] = None,
    doc_id: Optional[str] = None
) -> int:
    """
    Count chunks in LanceDB.
    
    Args:
        dataroom_id: Optional filter by dataroom
        doc_id: Optional filter by document
        
    Returns:
        Number of chunks
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            return 0
        
        # Build query
        query = table.search()
        
        if dataroom_id:
            query = query.where(f"dataroom_id = '{dataroom_id}'")
        
        if doc_id:
            query = query.where(f"doc_id = '{doc_id}'")
        
        # Count results
        count = len(query.limit(1000000).to_list())  # LanceDB doesn't have direct count
        
        return count
    except Exception as e:
        logger.error(f"Error counting chunks in LanceDB: {e}")
        return 0


def update_chunk_embedding(chunk_id: str, embedding: List[float]) -> bool:
    """
    Update embedding for a specific chunk.
    Note: LanceDB doesn't support in-place updates, so we delete and reinsert.
    
    Args:
        chunk_id: Chunk ID
        embedding: New embedding vector
        
    Returns:
        True if successful, False otherwise
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            return False
        
        # Get existing chunk
        existing = get_chunk_by_id(chunk_id)
        if not existing:
            logger.warning(f"Chunk {chunk_id} not found")
            return False
        
        # Delete old entry
        table.delete(f"chunk_id = '{chunk_id}'")
        
        # Update embedding
        existing["embedding"] = np.array(embedding, dtype=np.float32).tolist()
        
        # Reinsert
        table.add([existing])
        
        logger.info(f"Updated embedding for chunk {chunk_id}")
        return True
    except Exception as e:
        logger.error(f"Error updating chunk embedding: {e}")
        return False


def create_index(
    metric: str = "cosine",
    num_partitions: int = 256,
    num_sub_vectors: int = 96
):
    """
    Create IVF-PQ index for faster similarity search.
    
    Args:
        metric: Distance metric (cosine, l2, dot)
        num_partitions: Number of IVF partitions
        num_sub_vectors: Number of sub-vectors for PQ
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            logger.warning("Chunks table does not exist")
            return
        
        logger.info("Creating IVF-PQ index...")
        table.create_index(
            metric=metric,
            num_partitions=num_partitions,
            num_sub_vectors=num_sub_vectors
        )
        logger.info("Index created successfully")
    except Exception as e:
        logger.error(f"Error creating index: {e}")


def optimize_table():
    """
    Optimize the chunks table by compacting small files.
    """
    try:
        table = get_chunks_table(create_if_not_exists=False)
        if not table:
            logger.warning("Chunks table does not exist")
            return
        
        logger.info("Optimizing table...")
        table.optimize()
        logger.info("Table optimized successfully")
    except Exception as e:
        logger.error(f"Error optimizing table: {e}")

