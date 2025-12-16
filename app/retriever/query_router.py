"""Query routing module to determine if a query should use simple or complex retrieval path."""
import logging
import re
from typing import Set, Optional

logger = logging.getLogger(__name__)


class QueryRouter:
    """
    Routes queries to simple (fast) or complex (full pipeline) retrieval paths.
    
    Simple queries: Fast vector search → template/small LLM
    Complex queries: Full hybrid pipeline → reranking → large LLM
    
    Criteria for simple:
    - Starts with who/when/where/what is AND short (<7 tokens)
    - BUT: If contains legal/domain terms → force complex
    
    Criteria for complex:
    - Contains calculations, comparisons, multi-step reasoning
    - Contains legal/domain-specific terms
    - Long queries (>7 tokens) even if starting with simple words
    """
    
    def __init__(self, legal_terms: Optional[Set[str]] = None):
        """
        Initialize query router.
        
        Args:
            legal_terms: Set of legal/domain-specific terms (from query expander)
        """
        self.legal_terms = legal_terms or set()
        
        # Simple query patterns (who, when, where, what is)
        self.simple_patterns = [
            r'^(who|when|where|what is|what are|what was|what were)\b',
            r'^(who|when|where|what)\s+\w+\s+(is|are|was|were)\b'
        ]
        
        # Complex query indicators
        self.complex_indicators = [
            r'\b(calculate|compare|difference|similar|versus|vs\.?|versus)\b',
            r'\b(how many|how much|how often|how long)\b',
            r'\b(explain|analyze|evaluate|assess|describe in detail)\b',
            r'\b(relationship|correlation|cause|effect|impact)\b',
            r'\b(all|every|each|list|summarize|overview)\b',
            r'\b(and|or|but|also|additionally|furthermore)\b',  # Multiple concepts
        ]
        
        logger.info(f"✅ QueryRouter initialized with {len(self.legal_terms)} legal terms")
    
    def _count_tokens(self, text: str) -> int:
        """
        Simple token count (word count approximation).
        
        Args:
            text: Input text
        
        Returns:
            Approximate token count
        """
        # Simple word count (can be improved with actual tokenizer)
        words = text.strip().split()
        return len(words)
    
    def _contains_legal_terms(self, query: str) -> bool:
        """
        Check if query contains legal/domain-specific terms.
        
        Args:
            query: Query text
        
        Returns:
            True if contains legal terms
        """
        if not self.legal_terms:
            return False
        
        query_lower = query.lower()
        for term in self.legal_terms:
            if term.lower() in query_lower:
                logger.debug(f"Found legal term in query: '{term}'")
                return True
        return False
    
    def _matches_simple_pattern(self, query: str) -> bool:
        """
        Check if query matches simple question patterns.
        
        Args:
            query: Query text
        
        Returns:
            True if matches simple pattern
        """
        query_lower = query.lower().strip()
        for pattern in self.simple_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                logger.debug(f"Query matches simple pattern: {pattern}")
                return True
        return False
    
    def _has_complex_indicators(self, query: str) -> bool:
        """
        Check if query contains complex reasoning indicators.
        
        Args:
            query: Query text
        
        Returns:
            True if contains complex indicators
        """
        query_lower = query.lower()
        for indicator in self.complex_indicators:
            if re.search(indicator, query_lower, re.IGNORECASE):
                logger.debug(f"Query contains complex indicator: {indicator}")
                return True
        return False
    
    def is_simple(self, query: str) -> bool:
        """
        Determine if query should use simple (fast) path.
        
        Logic:
        1. If contains legal/domain terms → COMPLEX (force)
        2. If has complex indicators → COMPLEX
        3. If matches simple pattern AND short (<7 tokens) → SIMPLE
        4. Otherwise → COMPLEX (default to complex for safety)
        
        Args:
            query: User query text
        
        Returns:
            True if query should use simple path, False for complex path
        """
        if not query or not query.strip():
            return False  # Empty query → complex (shouldn't happen)
        
        query = query.strip()
        token_count = self._count_tokens(query)
        
        # Rule 1: If contains legal terms → force COMPLEX
        if self._contains_legal_terms(query):
            logger.info(f"🔴 Query routed to COMPLEX (contains legal terms): '{query[:50]}...'")
            return False
        
        # Rule 2: If has complex indicators → COMPLEX
        if self._has_complex_indicators(query):
            logger.info(f"🔴 Query routed to COMPLEX (has complex indicators): '{query[:50]}...'")
            return False
        
        # Rule 3: If matches simple pattern AND short → SIMPLE
        if self._matches_simple_pattern(query) and token_count < 7:
            logger.info(f"🟢 Query routed to SIMPLE (simple pattern + short): '{query[:50]}...' ({token_count} tokens)")
            return True
        
        # Rule 4: Default to COMPLEX (safety)
        logger.info(f"🔴 Query routed to COMPLEX (default): '{query[:50]}...' ({token_count} tokens)")
        return False
    
    def route(self, query: str) -> str:
        """
        Route query to simple or complex path.
        
        Args:
            query: User query text
        
        Returns:
            "simple" or "complex"
        """
        return "simple" if self.is_simple(query) else "complex"


# Singleton instance
_router_instance = None

def get_query_router(legal_terms: Optional[Set[str]] = None) -> QueryRouter:
    """
    Get or create query router singleton.
    
    Args:
        legal_terms: Optional set of legal terms (if None, will be empty)
    
    Returns:
        QueryRouter instance
    """
    global _router_instance
    if _router_instance is None:
        _router_instance = QueryRouter(legal_terms=legal_terms)
    return _router_instance


