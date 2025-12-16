"""Structured field extraction with deterministic-first scoring and LLM tie-breaking."""
import logging
import re
import random
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from collections import defaultdict

from app.retriever.models import ChunkResult
from app.retriever.field_scorer import (
    compute_meta_match_score,
    compute_recency_score,
    compute_granularity_score,
    compute_proximity_score,
    compute_combined_score
)

logger = logging.getLogger(__name__)

# Try to import agent for LLM tie-breaking
try:
    from app.retriever.agent import get_agent
    AGENT_AVAILABLE = True
except ImportError:
    AGENT_AVAILABLE = False
    logger.warning("Agent not available. LLM tie-breaking will be disabled.")


class StructuredExtractor:
    """
    Extracts structured financial fields (Revenue, EBITDA, etc.) from documents.
    
    Uses deterministic-first approach:
    1. Aggregate candidates from chunks
    2. Score deterministically (meta_match, recency, granularity, proximity)
    3. LLM tie-breaking on top 10 candidates only
    """
    
    def __init__(self):
        """Initialize the structured extractor."""
        self.agent = None
        if AGENT_AVAILABLE:
            try:
                self.agent = get_agent()
            except Exception as e:
                logger.warning(f"Failed to initialize agent for LLM tie-breaking: {e}")
        
        # Field label mappings (canonical -> synonyms)
        self.field_labels = {
            "Revenue": ["revenue", "sales", "turnover", "income", "receipts"],
            "EBITDA": ["ebitda", "earnings before interest", "operating profit"],
            "Profit": ["profit", "net income", "earnings", "bottom line"],
            "Cash Flow": ["cash flow", "cash generation", "liquidity"],
            "Assets": ["assets", "property", "holdings", "investments"],
            "Liabilities": ["liabilities", "debt", "obligations"],
        }
        
        logger.info("✅ StructuredExtractor initialized")
    
    def extract_fields(
        self,
        query: str,
        chunks: List[ChunkResult],
        fields: Optional[List[str]] = None,
        projectid: Optional[str] = None,
        fileid: Optional[str] = None,
        top_k_per_field: int = 10,
        diversity_random: int = 2
    ) -> Dict[str, Any]:
        """
        Extract structured fields from chunks.
        
        Args:
            query: User query (used to detect which fields to extract)
            chunks: List of ChunkResult objects to search
            fields: Optional list of field names to extract (auto-detected from query if None)
            projectid: Optional project ID
            fileid: Optional file ID
            top_k_per_field: Number of top candidates to keep per field
            diversity_random: Number of random low-scoring candidates to add for diversity
        
        Returns:
            {
                "field_name": [
                    {
                        "value": "2,500,000",
                        "doc_id": "...",
                        "page": 3,
                        "table_id": "t5",
                        "proximity": 0.92,
                        "granularity": 3,
                        "score": 0.85,
                        "chunk_ref": "...",
                        "text_snippet": "..."
                    },
                    ...
                ],
                ...
            }
        """
        if not chunks:
            logger.warning("No chunks provided for extraction")
            return {}
        
        # Auto-detect fields from query if not provided
        if fields is None:
            fields = self._detect_fields_from_query(query)
        
        if not fields:
            logger.warning(f"No fields detected from query: {query}")
            return {}
        
        logger.info(f"Extracting fields: {fields} from {len(chunks)} chunks")
        
        # Debug: Log sample chunk texts to understand what we're working with
        if chunks:
            sample_chunk = chunks[0]
            sample_text = sample_chunk.text if hasattr(sample_chunk, 'text') else str(sample_chunk.get('text', ''))[:200]
            logger.debug(f"Sample chunk text (first 200 chars): {sample_text}")
        
        result = {}
        
        for field in fields:
            try:
                candidates = self._aggregate_candidates(chunks, field)
                logger.info(f"Found {len(candidates)} candidates for field '{field}'")
                
                if not candidates:
                    # Debug: Check if field synonyms are matching
                    field_synonyms = self.field_labels.get(field, [field.lower()])
                    logger.debug(f"Field '{field}' synonyms: {field_synonyms}")
                    
                    # Check if any chunks contain the field label
                    chunks_with_label = 0
                    for chunk in chunks[:5]:  # Check first 5 chunks
                        chunk_text = chunk.text if hasattr(chunk, 'text') else str(chunk.get('text', ''))
                        chunk_lower = chunk_text.lower()
                        if any(synonym in chunk_lower for synonym in field_synonyms):
                            chunks_with_label += 1
                            logger.debug(f"Found field label in chunk: {chunk_text[:100]}")
                    
                    logger.debug(f"Chunks containing field label '{field}': {chunks_with_label}/{min(5, len(chunks))}")
                    
                    result[field] = []
                    continue
                
                # Score candidates deterministically
                scored_candidates = self._score_deterministically(candidates, field, chunks)
                
                # Filter out candidates below minimum score threshold
                MIN_SCORE_THRESHOLD = 0.3  # Require at least 30% confidence
                scored_candidates = [c for c in scored_candidates if c["score"] >= MIN_SCORE_THRESHOLD]
                
                if not scored_candidates:
                    logger.warning(f"No candidates met minimum score threshold ({MIN_SCORE_THRESHOLD}) for field '{field}'")
                    result[field] = []
                    continue
                
                # Select top candidates with diversity
                top_candidates = self._select_top_with_diversity(
                    scored_candidates,
                    top_k=top_k_per_field,
                    diversity_random=diversity_random
                )
                
                # LLM tie-breaking (if available)
                if self.agent and len(top_candidates) > 1:
                    final_candidates = self._llm_tie_break(field, top_candidates, query)
                else:
                    final_candidates = top_candidates
                
                result[field] = final_candidates
                logger.info(f"✅ Extracted {len(final_candidates)} values for '{field}'")
                
                # 🔍 DETAILED DEBUG LOGGING
                logger.info(f"🔍 [DEBUG] Field '{field}' extraction details:")
                logger.info(f"   Total candidates found: {len(candidates)}")
                logger.info(f"   Top candidates after scoring: {len(scored_candidates)}")
                logger.info(f"   Final candidates selected: {len(final_candidates)}")
                
                if final_candidates:
                    logger.info(f"   📊 Top 5 candidates:")
                    for i, candidate in enumerate(final_candidates[:5], 1):
                        logger.info(f"      {i}. Value: '{candidate['value']}'")
                        logger.info(f"         Score: {candidate.get('score', 0):.4f} "
                                  f"(meta={candidate.get('meta_match', 0):.2f}, "
                                  f"recency={candidate.get('recency', 0):.2f}, "
                                  f"granularity={candidate.get('granularity', 0):.2f}, "
                                  f"proximity={candidate.get('proximity', 0):.2f})")
                        logger.info(f"         Page: {candidate.get('page', 'N/A')}, "
                                  f"Chunk: {candidate.get('chunk_ref', 'N/A')[:20] if candidate.get('chunk_ref') else 'N/A'}...")
                        logger.info(f"         Has label in chunk: {candidate.get('has_field_label_in_chunk', False)}")
                        snippet = candidate.get('text_snippet', '')[:150]
                        logger.info(f"         Context: ...{snippet}...")
                        logger.info("")
                else:
                    logger.warning(f"   ⚠️  No candidates found for field '{field}'")
                    # Show why no candidates were found
                    logger.info(f"   Debugging: Checked {len(chunks)} chunks")
                    if chunks:
                        sample_texts = []
                        for chunk in chunks[:3]:
                            chunk_text = chunk.text if hasattr(chunk, 'text') else str(chunk.get('text', ''))
                            sample_texts.append(chunk_text[:100])
                        logger.info(f"   Sample chunk texts: {sample_texts}")
                
            except Exception as e:
                logger.error(f"Error extracting field '{field}': {e}", exc_info=True)
                result[field] = []
        
        return result
    
    def _detect_fields_from_query(self, query: str) -> List[str]:
        """Detect which fields to extract from the query."""
        query_lower = query.lower()
        detected_fields = []
        
        for field_name, synonyms in self.field_labels.items():
            for synonym in synonyms:
                if synonym in query_lower:
                    detected_fields.append(field_name)
                    break
        
        return detected_fields
    
    def _aggregate_candidates(
        self,
        chunks: List[ChunkResult],
        field: str
    ) -> List[Dict[str, Any]]:
        """
        Step 1: Aggregate all candidates for a field.
        
        Scans chunks for numbers that might match the field.
        Improved: Extracts numbers from ALL chunks, not just those with field labels.
        """
        candidates = []
        field_synonyms = self.field_labels.get(field, [field.lower()])
        
        # Improved pattern to match numbers (including currency symbols, commas, parentheses for negatives)
        # Matches: $1,234.56, (1,234), 1234.56M, €1,234, etc.
        number_pattern = r'\(?\s*[\$€£¥]?\s*[\d,]+(?:\.\d+)?\s*[MBK]?\s*\)?'
        
        # Helper function to get chunk attributes
        def _get_chunk_attr(chunk, attr, default=None):
            if hasattr(chunk, attr):
                return getattr(chunk, attr, default)
            elif isinstance(chunk, dict):
                return chunk.get(attr, default)
            return default
        
        # First pass: Find chunks with field labels (high priority)
        chunks_with_labels = []
        chunks_without_labels = []
        
        for chunk in chunks:
            # Handle both ChunkResult objects and dicts
            if hasattr(chunk, 'text'):
                chunk_text = chunk.text
            elif isinstance(chunk, dict):
                chunk_text = str(chunk.get('text', ''))
            else:
                continue
            
            if not chunk_text:
                continue
            
            chunk_lower = chunk_text.lower()
            
            # Check if field label appears in chunk
            has_field_label = False
            for synonym in field_synonyms:
                if synonym in chunk_lower:
                    has_field_label = True
                    break
            
            if has_field_label:
                chunks_with_labels.append(chunk)
            else:
                chunks_without_labels.append(chunk)
        
        # Process chunks with labels first (higher priority)
        all_chunks_to_process = chunks_with_labels + chunks_without_labels
        
        logger.debug(f"Processing {len(chunks_with_labels)} chunks with field labels, {len(chunks_without_labels)} without")
        
        for chunk in all_chunks_to_process:
            # Handle both ChunkResult objects and dicts
            if hasattr(chunk, 'text'):
                chunk_text = chunk.text
            elif isinstance(chunk, dict):
                chunk_text = str(chunk.get('text', ''))
            else:
                continue
            
            if not chunk_text:
                continue
            
            chunk_lower = chunk_text.lower()
            
            # Check if field label appears in this chunk
            has_field_label = any(synonym in chunk_lower for synonym in field_synonyms)
            
            # Extract all numbers from chunk
            number_matches = list(re.finditer(number_pattern, chunk_text))
            
            if not number_matches:
                continue
            
            # Get chunk metadata
            chunk_ref = _get_chunk_attr(chunk, 'chunk_ref', '')
            fileid = _get_chunk_attr(chunk, 'fileid', '')
            page_range = _get_chunk_attr(chunk, 'page_range', [0, 0])
            object_type = _get_chunk_attr(chunk, 'object_type', 'narrative')
            metadata = _get_chunk_attr(chunk, 'metadata', {})
            
            for match in number_matches:
                value = match.group(0).strip()
                value_pos = match.start()
                
                # Clean up value (remove parentheses if they're just formatting)
                value_clean = value.replace('(', '').replace(')', '').strip()
                
                # Skip if value is too short (likely not a real number)
                value_clean_numeric = value_clean.replace('$', '').replace('€', '').replace('£', '').replace('¥', '').replace(',', '').replace('.', '').strip()
                if len(value_clean_numeric) < 2:
                    continue
                
                # Filter out common non-financial numbers
                # Skip years (1900-2100) unless label is nearby
                if value_clean_numeric.isdigit() and 1900 <= int(value_clean_numeric) <= 2100:
                    if not has_field_label:
                        logger.debug(f"   Skipping year '{value_clean}' - not a financial value")
                        continue
                
                # Skip single digits that are likely section numbers (unless label is nearby)
                if len(value_clean_numeric) == 1 and value_clean_numeric.isdigit():
                    if not has_field_label:
                        logger.debug(f"   Skipping single digit '{value_clean}' - likely section number")
                        continue
                
                # Skip values that are clearly dates (e.g., "30," from "June 30")
                if ',' in value_clean and not has_field_label:
                    # Check if it's part of a date pattern
                    date_pattern = r'\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d+'
                    if re.search(date_pattern, chunk_text.lower()):
                        logger.debug(f"   Skipping date value '{value_clean}'")
                        continue
                
                # Extract text snippet around the value (larger context for better matching)
                snippet_start = max(0, value_pos - 100)
                snippet_end = min(len(chunk_text), value_pos + len(value) + 100)
                text_snippet = chunk_text[snippet_start:snippet_end]
                
                candidate = {
                    "value": value_clean,
                    "doc_id": fileid,  # Using fileid as doc_id
                    "page": page_range[0] if page_range else 0,
                    "table_id": metadata.get("table_id") if isinstance(metadata, dict) else None,
                    "chunk_ref": chunk_ref,
                    "text_snippet": text_snippet,
                    "object_type": object_type,
                    "metadata": metadata if isinstance(metadata, dict) else {},
                    "value_position": value_pos,
                    "chunk_text": chunk_text,
                    "has_field_label_in_chunk": has_field_label,  # Track if label is in same chunk
                }
                
                candidates.append(candidate)
        
        logger.info(f"Found {len(candidates)} number candidates (from {len(chunks_with_labels)} chunks with labels, {len(chunks_without_labels)} without)")
        
        # Filter: Only keep candidates where field label is nearby (within reasonable distance)
        filtered_candidates = []
        search_radius = 300  # Characters to search around the value
        
        for candidate in candidates:
            chunk_text = candidate["chunk_text"]
            value_pos = candidate["value_position"]
            
            # Check if field label appears within search radius of the value
            search_start = max(0, value_pos - search_radius)
            search_end = min(len(chunk_text), value_pos + len(candidate["value"]) + search_radius)
            search_window = chunk_text[search_start:search_end].lower()
            
            # Check if any field synonym appears in the search window
            has_label_nearby = any(synonym in search_window for synonym in field_synonyms)
            
            if has_label_nearby or candidate.get("has_field_label_in_chunk", False):
                filtered_candidates.append(candidate)
            else:
                logger.debug(f"   Filtered out '{candidate['value']}' - no '{field}' label within {search_radius} chars")
        
        logger.info(f"   After filtering: {len(filtered_candidates)}/{len(candidates)} candidates have field label nearby")
        candidates = filtered_candidates
        
        # 🔍 DEBUG: Log sample candidates
        if candidates:
            logger.debug(f"   Sample candidates (first 3):")
            for i, cand in enumerate(candidates[:3], 1):
                logger.debug(f"      {i}. Value: '{cand['value']}', "
                           f"Has label: {cand.get('has_field_label_in_chunk', False)}, "
                           f"Page: {cand.get('page', 'N/A')}")
        
        return candidates
    
    def _score_deterministically(
        self,
        candidates: List[Dict[str, Any]],
        field: str,
        chunks: List[ChunkResult]
    ) -> List[Dict[str, Any]]:
        """
        Step 2: Score candidates deterministically.
        
        Computes combined score using meta_match, recency, granularity, proximity.
        Improved: Better handling for candidates where label might be in different chunk.
        """
        field_synonyms = self.field_labels.get(field, [field.lower()])
        field_label = field  # Use canonical name
        
        # Build a map of chunk texts for cross-chunk proximity checking
        chunk_texts_by_ref = {}
        for chunk in chunks:
            chunk_ref = chunk.chunk_ref if hasattr(chunk, 'chunk_ref') else chunk.get('chunk_ref', '')
            if hasattr(chunk, 'text'):
                chunk_texts_by_ref[chunk_ref] = chunk.text
            elif isinstance(chunk, dict):
                chunk_texts_by_ref[chunk_ref] = chunk.get('text', '')
        
        scored_candidates = []
        
        for candidate in candidates:
            chunk_text = candidate["chunk_text"]
            value = candidate["value"]
            object_type = candidate["object_type"]
            metadata = candidate["metadata"]
            has_label_in_chunk = candidate.get("has_field_label_in_chunk", False)
            
            # Compute individual scores
            meta_match = compute_meta_match_score(
                chunk_text=chunk_text,
                field_label=field_label,
                chunk_metadata=metadata
            )
            
            # Heavy penalty if label is not in chunk and meta_match is low
            if not has_label_in_chunk and meta_match < 0.3:
                # Reduce score significantly if label is not nearby
                meta_match = meta_match * 0.1  # Reduce by 90%
                logger.debug(f"   Heavy penalty for '{value}': label not in chunk, meta_match={meta_match:.4f}")
            
            # Boost meta_match if label is in the same chunk
            if has_label_in_chunk and meta_match < 0.5:
                meta_match = 0.7  # Boost score if label is present
            
            # Check nearby chunks for field labels (cross-chunk proximity)
            if meta_match < 0.5:
                # Check adjacent chunks for field labels
                current_chunk_ref = candidate.get("chunk_ref", "")
                if current_chunk_ref:
                    # Try to find field label in nearby chunks
                    for chunk_ref, nearby_text in chunk_texts_by_ref.items():
                        if chunk_ref != current_chunk_ref:
                            nearby_lower = nearby_text.lower()
                            for synonym in field_synonyms:
                                if synonym in nearby_lower:
                                    # Found label in nearby chunk - boost proximity score
                                    meta_match = max(meta_match, 0.5)
                                    break
                            if meta_match >= 0.5:
                                break
            
            # Recency (using chunk creation time if available)
            recency = compute_recency_score(
                chunk_created_at=None,  # Could extract from chunk if available
                document_date=None,
                reference_date=datetime.utcnow()
            )
            
            granularity = compute_granularity_score(
                object_type=object_type,
                chunk_metadata=metadata
            )
            
            proximity = compute_proximity_score(
                chunk_text=chunk_text,
                field_label=field_label,
                value=value
            )
            
            # Heavy penalty for proximity if label is not nearby
            if not has_label_in_chunk and proximity < 0.3:
                proximity = proximity * 0.1  # Reduce by 90%
            
            # Boost proximity if label is in same chunk
            if has_label_in_chunk and proximity < 0.5:
                proximity = 0.7
            
            # Combined score
            combined_score = compute_combined_score(
                meta_match=meta_match,
                recency=recency,
                granularity=granularity,
                proximity=proximity
            )
            
            # Add scores to candidate
            candidate["meta_match"] = meta_match
            candidate["recency"] = recency
            candidate["granularity"] = granularity
            candidate["proximity"] = proximity
            candidate["score"] = combined_score
            
            scored_candidates.append(candidate)
        
        # Sort by score (descending)
        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        
        logger.debug(f"Scored {len(scored_candidates)} candidates. Top score: {scored_candidates[0]['score']:.3f}" if scored_candidates else "No candidates to score")
        
        return scored_candidates
    
    def _select_top_with_diversity(
        self,
        scored_candidates: List[Dict[str, Any]],
        top_k: int = 10,
        diversity_random: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Select top candidates with diversity.
        
        Returns: top (top_k - diversity_random) by score + diversity_random random low-scoring candidates
        """
        if len(scored_candidates) <= top_k:
            return scored_candidates
        
        # Top candidates by score
        top_by_score = scored_candidates[:top_k - diversity_random]
        
        # Random low-scoring candidates for diversity
        remaining = scored_candidates[top_k - diversity_random:]
        if remaining and diversity_random > 0:
            random_low = random.sample(
                remaining,
                min(diversity_random, len(remaining))
            )
            top_candidates = top_by_score + random_low
        else:
            top_candidates = top_by_score
        
        # Re-sort by score
        top_candidates.sort(key=lambda x: x["score"], reverse=True)
        
        return top_candidates
    
    def _llm_tie_break(
        self,
        field: str,
        candidates: List[Dict[str, Any]],
        query: str
    ) -> List[Dict[str, Any]]:
        """
        Step 3: LLM tie-breaking.
        
        LLM resolves ties from the pre-scored shortlist.
        Only picks from top candidates, doesn't search all numbers.
        """
        if not self.agent or not self.agent.model:
            logger.debug("LLM not available, returning top-scored candidate")
            return candidates[:1] if candidates else []
        
        if len(candidates) == 1:
            return candidates
        
        try:
            # Create prompt for LLM
            prompt = self._create_tie_break_prompt(field, candidates, query)
            
            # Generate response
            response = self.agent.model(
                prompt,
                max_tokens=200,
                temperature=0.1,
                stop=["</response>", "\n\n"],
                echo=False
            )
            
            text = response['choices'][0]['text'].strip()
            
            # Parse LLM response to get best candidate index
            best_idx = self._parse_llm_response(text, len(candidates))
            
            if best_idx is not None and 0 <= best_idx < len(candidates):
                # Return top candidate (LLM-selected) + rest sorted by score
                best_candidate = candidates[best_idx]
                rest = [c for i, c in enumerate(candidates) if i != best_idx]
                return [best_candidate] + rest
            else:
                # Fallback: return top-scored candidate
                logger.warning(f"LLM returned invalid index {best_idx}, using top-scored candidate")
                return candidates[:1]
                
        except Exception as e:
            logger.error(f"Error in LLM tie-breaking: {e}", exc_info=True)
            # Fallback: return top-scored candidate
            return candidates[:1] if candidates else []
    
    def _create_tie_break_prompt(
        self,
        field: str,
        candidates: List[Dict[str, Any]],
        query: str
    ) -> str:
        """Create prompt for LLM tie-breaking."""
        candidates_text = ""
        for i, candidate in enumerate(candidates):
            candidates_text += f"""
{i + 1}. Value: {candidate['value']}
   Page: {candidate['page']}
   Score: {candidate['score']:.3f}
   Context: {candidate['text_snippet'][:200]}...
"""
        
        prompt = f"""You are a financial data extraction assistant. From the pre-filtered candidates below, select the ONE most accurate value for the field "{field}".

User Query: "{query}"

Candidates (already scored and filtered):
{candidates_text}

Respond with ONLY the candidate number (1-{len(candidates)}) that best matches the query.

Response:"""
        
        return prompt
    
    def _parse_llm_response(self, text: str, num_candidates: int) -> Optional[int]:
        """Parse LLM response to extract candidate index."""
        # Try to extract number from response
        numbers = re.findall(r'\d+', text)
        if numbers:
            idx = int(numbers[0]) - 1  # Convert to 0-based index
            if 0 <= idx < num_candidates:
                return idx
        
        # Fallback: look for "candidate 1", "option 2", etc.
        patterns = [
            r'candidate\s+(\d+)',
            r'option\s+(\d+)',
            r'number\s+(\d+)',
            r'#(\d+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                idx = int(match.group(1)) - 1
                if 0 <= idx < num_candidates:
                    return idx
        
        return None


# Global instance
_structured_extractor_instance: Optional[StructuredExtractor] = None


def get_structured_extractor() -> StructuredExtractor:
    """Get or create the global structured extractor instance."""
    global _structured_extractor_instance
    if _structured_extractor_instance is None:
        _structured_extractor_instance = StructuredExtractor()
    return _structured_extractor_instance

