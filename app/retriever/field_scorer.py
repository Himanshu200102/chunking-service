"""Deterministic scoring functions for structured field extraction."""
import logging
import re
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


def compute_meta_match_score(
    chunk_text: str,
    field_label: str,
    chunk_metadata: Optional[Dict[str, Any]] = None
) -> float:
    """
    Compute metadata match score (0.0 to 1.0).
    
    Checks if the field label appears near the candidate value in the chunk.
    Higher score = label is closer to the value.
    
    Args:
        chunk_text: The chunk text content
        field_label: The field label to match (e.g., "Revenue", "EBITDA")
        chunk_metadata: Optional chunk metadata
    
    Returns:
        Score between 0.0 and 1.0
    """
    if not chunk_text or not field_label:
        return 0.0
    
    chunk_lower = chunk_text.lower()
    label_lower = field_label.lower()
    
    # Check for exact label match
    if label_lower in chunk_lower:
        # Find position of label
        label_pos = chunk_lower.find(label_lower)
        
        # Check if there's a number nearby (within 100 characters)
        # Look for numbers after the label
        text_after_label = chunk_text[label_pos + len(field_label):label_pos + len(field_label) + 100]
        if re.search(r'[\d,.\$€£¥]+', text_after_label):
            return 1.0
        
        # Check if number appears before label (within 50 chars)
        text_before_label = chunk_text[max(0, label_pos - 50):label_pos]
        if re.search(r'[\d,.\$€£¥]+', text_before_label):
            return 0.9
    
    # Check for synonyms/variations
    synonyms = {
        "revenue": ["revenue", "sales", "turnover", "income", "receipts"],
        "ebitda": ["ebitda", "earnings before interest", "operating profit"],
        "profit": ["profit", "net income", "earnings", "bottom line"],
        "cash flow": ["cash flow", "cash generation", "liquidity"],
    }
    
    label_key = label_lower
    for key, syns in synonyms.items():
        if label_lower in syns:
            label_key = key
            break
    
    if label_key in synonyms:
        for synonym in synonyms[label_key]:
            if synonym in chunk_lower:
                return 0.7
    
    # Check table headers/captions
    if chunk_metadata:
        caption = chunk_metadata.get("caption", "")
        if caption and label_lower in caption.lower():
            return 0.8
        
        # Check if it's a table with headers
        if chunk_metadata.get("object_type") == "table":
            # Tables with headers are more likely to have structured data
            if chunk_metadata.get("has_header", False):
                return 0.6
    
    return 0.0


def compute_recency_score(
    chunk_created_at: Optional[datetime] = None,
    document_date: Optional[datetime] = None,
    reference_date: Optional[datetime] = None
) -> float:
    """
    Compute recency score (0.0 to 1.0).
    
    More recent documents/chunks get higher scores.
    
    Args:
        chunk_created_at: When the chunk was created
        document_date: Document effective/published date
        reference_date: Reference date (defaults to now)
    
    Returns:
        Score between 0.0 and 1.0
    """
    if reference_date is None:
        reference_date = datetime.utcnow()
    
    # Prefer document_date if available
    date_to_use = document_date or chunk_created_at
    
    if date_to_use is None:
        # No date info = neutral score
        return 0.5
    
    # Calculate days difference
    try:
        days_diff = (reference_date - date_to_use).days
        
        # Normalize: newer = higher score
        # Documents within 30 days = 1.0
        # Documents older than 365 days = 0.3
        if days_diff <= 30:
            return 1.0
        elif days_diff <= 90:
            return 0.9
        elif days_diff <= 180:
            return 0.7
        elif days_diff <= 365:
            return 0.5
        else:
            return 0.3
    except Exception as e:
        logger.warning(f"Error computing recency score: {e}")
        return 0.5


def compute_granularity_score(
    object_type: str,
    chunk_metadata: Optional[Dict[str, Any]] = None
) -> float:
    """
    Compute granularity score (0.0 to 1.0).
    
    Higher granularity = more structured data.
    Table cells (3) > Paragraphs (2) > Headers (1)
    
    Args:
        object_type: Type of chunk ("table", "narrative", "figure", etc.)
        chunk_metadata: Optional chunk metadata
    
    Returns:
        Score between 0.0 and 1.0
    """
    # Table cells/rows = highest granularity
    if object_type == "table":
        # Check if it's a specific table row (more granular)
        if chunk_metadata:
            if chunk_metadata.get("block_type") == "table_row":
                return 1.0
            elif chunk_metadata.get("object_type") == "table":
                return 0.9
        
        return 0.8
    
    # Key-value pairs (structured data)
    if object_type == "other" and chunk_metadata:
        if chunk_metadata.get("source_type") == "key_value_item":
            return 0.9
    
    # Paragraphs = medium granularity
    if object_type == "narrative":
        return 0.6
    
    # Headers = lower granularity
    if chunk_metadata and chunk_metadata.get("block_type") == "heading":
        return 0.4
    
    # Figures = low granularity (usually summaries)
    if object_type == "figure":
        return 0.3
    
    # Default
    return 0.5


def compute_proximity_score(
    chunk_text: str,
    field_label: str,
    value: str
) -> float:
    """
    Compute proximity score (0.0 to 1.0).
    
    Measures how close the field label is to the value in the text.
    
    Args:
        chunk_text: The chunk text content
        field_label: The field label (e.g., "Revenue")
        value: The candidate value
    
    Returns:
        Score between 0.0 and 1.0
    """
    if not chunk_text or not field_label or not value:
        return 0.0
    
    chunk_lower = chunk_text.lower()
    label_lower = field_label.lower()
    value_clean = re.sub(r'[^\d,.\-]', '', value)  # Extract numeric part
    
    if not value_clean:
        return 0.0
    
    # Find label position
    label_pos = chunk_lower.find(label_lower)
    if label_pos == -1:
        return 0.0
    
    # Find value position (look for numeric pattern)
    value_pattern = re.escape(value_clean.replace(',', '').replace('.', ''))
    value_matches = list(re.finditer(r'[\d,.\$€£¥]+', chunk_text))
    
    if not value_matches:
        return 0.0
    
    # Find closest value to label
    min_distance = float('inf')
    for match in value_matches:
        value_pos = match.start()
        distance = abs(value_pos - label_pos)
        min_distance = min(min_distance, distance)
    
    # Normalize distance: 0-50 chars = 1.0, 50-100 = 0.8, 100-200 = 0.6, >200 = 0.3
    if min_distance <= 50:
        return 1.0
    elif min_distance <= 100:
        return 0.8
    elif min_distance <= 200:
        return 0.6
    elif min_distance <= 500:
        return 0.4
    else:
        return 0.2


def compute_combined_score(
    meta_match: float,
    recency: float,
    granularity: float,
    proximity: float,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Compute combined deterministic score.
    
    Default weights:
    - meta_match: 0.4
    - recency: 0.25
    - granularity: 0.20
    - proximity: 0.15
    
    Args:
        meta_match: Metadata match score
        recency: Recency score
        granularity: Granularity score
        proximity: Proximity score
        weights: Optional custom weights
    
    Returns:
        Combined score between 0.0 and 1.0
    """
    if weights is None:
        weights = {
            "meta_match": 0.4,
            "recency": 0.25,
            "granularity": 0.20,
            "proximity": 0.15
        }
    
    # Normalize weights to sum to 1.0
    total_weight = sum(weights.values())
    if total_weight > 0:
        weights = {k: v / total_weight for k, v in weights.items()}
    
    score = (
        weights.get("meta_match", 0.4) * meta_match +
        weights.get("recency", 0.25) * recency +
        weights.get("granularity", 0.20) * granularity +
        weights.get("proximity", 0.15) * proximity
    )
    
    return min(1.0, max(0.0, score))  # Clamp between 0 and 1

