"""Query expansion module using domain-specific synonym dictionaries and embedding-based fallback."""
import logging
import os
import yaml
import time
from typing import List, Dict, Set, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# Try to import KeyBERT for embedding-based expansion (optional)
try:
    from keybert import KeyBERT
    KEYBERT_AVAILABLE = True
except ImportError:
    KEYBERT_AVAILABLE = False
    logger.warning("KeyBERT not available. Embedding-based expansion will be disabled. Install with: pip install keybert")

# Try to import sentence transformers as fallback
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("SentenceTransformers not available for fallback expansion.")


class QueryExpander:
    """
    Expands queries using domain-specific synonym dictionaries and embedding-based fallback.
    
    Pipeline:
    1. Load domain dictionaries (Finance, Legal, M&A, Research)
    2. Check query terms against dictionaries (fast lookup)
    3. If no match, use KeyBERT or SBERT for embedding-based expansion
    4. Return expanded query with OR terms for BM25, or expanded text for dense search
    """
    
    def __init__(self, enable_embedding_fallback: bool = True):
        """
        Initialize query expander.
        
        Args:
            enable_embedding_fallback: Whether to use KeyBERT/SBERT if dictionary misses
        """
        self.enable_embedding_fallback = enable_embedding_fallback
        self.domain_dicts: Dict[str, Dict[str, List[str]]] = {}
        self._keybert_model = None
        self._sbert_model = None
        
        # Load domain dictionaries
        self._load_domain_dicts()
        
        logger.info(f"✅ QueryExpander initialized with {len(self.domain_dicts)} domain dictionaries")
        if KEYBERT_AVAILABLE and enable_embedding_fallback:
            logger.info("✅ KeyBERT available for embedding-based expansion")
        elif SENTENCE_TRANSFORMERS_AVAILABLE and enable_embedding_fallback:
            logger.info("✅ SentenceTransformers available for embedding-based expansion")
        else:
            logger.info("⚠️  Embedding-based expansion disabled (no KeyBERT or SentenceTransformers)")
    
    def _load_domain_dicts(self):
        """Load all domain dictionaries from YAML files."""
        dict_dir = Path(__file__).parent / "domain_dicts"
        
        domain_files = {
            "finance": "finance.yaml",
            "legal": "legal.yaml",
            "m_and_a": "m_and_a.yaml",
            "research": "research.yaml"
        }
        
        for domain, filename in domain_files.items():
            dict_path = dict_dir / filename
            if dict_path.exists():
                try:
                    with open(dict_path, 'r', encoding='utf-8') as f:
                        self.domain_dicts[domain] = yaml.safe_load(f) or {}
                    logger.info(f"✅ Loaded {domain} dictionary: {len(self.domain_dicts[domain])} terms")
                except Exception as e:
                    logger.error(f"❌ Failed to load {domain} dictionary from {dict_path}: {e}")
                    self.domain_dicts[domain] = {}
            else:
                logger.warning(f"⚠️  Dictionary file not found: {dict_path}")
                self.domain_dicts[domain] = {}
    
    def _get_keybert_model(self):
        """Lazy-load KeyBERT model."""
        if self._keybert_model is None and KEYBERT_AVAILABLE:
            try:
                logger.info("Loading KeyBERT model for query expansion...")
                # Use a small, fast model
                self._keybert_model = KeyBERT('all-MiniLM-L6-v2')
                logger.info("✅ KeyBERT model loaded")
            except Exception as e:
                logger.error(f"❌ Failed to load KeyBERT: {e}")
                self._keybert_model = None
        return self._keybert_model
    
    def _get_sbert_model(self):
        """Lazy-load SentenceTransformer model as fallback."""
        if self._sbert_model is None and SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                logger.info("Loading SentenceTransformer model for query expansion...")
                self._sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("✅ SentenceTransformer model loaded")
            except Exception as e:
                logger.error(f"❌ Failed to load SentenceTransformer: {e}")
                self._sbert_model = None
        return self._sbert_model
    
    def _expand_with_dictionary(self, query: str, domains: Optional[List[str]] = None) -> Set[str]:
        """
        Expand query using domain dictionaries.
        
        Args:
            query: Original query text
            domains: List of domains to check (None = all domains)
        
        Returns:
            Set of expanded terms (including original query terms)
        """
        expanded_terms = set()
        query_lower = query.lower()
        
        # Use all domains if not specified
        domains_to_check = domains or list(self.domain_dicts.keys())
        
        # Check each domain dictionary
        for domain in domains_to_check:
            if domain not in self.domain_dicts:
                continue
            
            domain_dict = self.domain_dicts[domain]
            
            # Check each canonical term and its synonyms
            for canonical_term, synonyms in domain_dict.items():
                # Check if query contains any synonym
                for synonym in synonyms:
                    if synonym.lower() in query_lower:
                        # Add all synonyms for this term
                        expanded_terms.update(synonyms)
                        logger.debug(f"Found match: '{synonym}' -> expanded to {synonyms}")
                        break
        
        # Always include original query
        expanded_terms.add(query)
        
        return expanded_terms
    
    def _expand_with_embedding(self, query: str, top_k: int = 3) -> List[str]:
        """
        Expand query using embedding-based similarity (KeyBERT or SBERT).
        
        Args:
            query: Original query text
            top_k: Number of similar terms to extract
        
        Returns:
            List of expanded terms
        """
        expanded_terms = [query]  # Always include original
        
        # Try KeyBERT first
        keybert_model = self._get_keybert_model()
        if keybert_model:
            try:
                # Extract keywords similar to the query
                keywords = keybert_model.extract_keywords(
                    query,
                    keyphrase_ngram_range=(1, 2),
                    stop_words='english',
                    top_n=top_k,
                    use_mmr=True,
                    diversity=0.5
                )
                # keywords is list of (term, score) tuples
                for term, score in keywords:
                    if term.lower() != query.lower() and score > 0.3:  # Threshold for relevance
                        expanded_terms.append(term)
                        logger.debug(f"KeyBERT expansion: '{term}' (score: {score:.3f})")
            except Exception as e:
                logger.warning(f"KeyBERT expansion failed: {e}")
        
        # Fallback to SBERT if KeyBERT not available
        elif self._get_sbert_model():
            try:
                # Simple approach: use model to find similar terms from dictionary
                # This is a simplified version - in practice, you'd have a corpus of terms
                logger.debug("Using SentenceTransformer for expansion (simplified)")
                # For now, just return original query
                # TODO: Implement full SBERT-based expansion with term corpus
            except Exception as e:
                logger.warning(f"SBERT expansion failed: {e}")
        
        return expanded_terms
    
    def expand(
        self,
        query: str,
        domains: Optional[List[str]] = None,
        use_embedding_fallback: Optional[bool] = None,
        return_format: str = "or_terms"
    ) -> str:
        """
        Expand a query using dictionaries and optional embedding-based fallback.
        
        Args:
            query: Original query text
            domains: List of domains to check (None = all domains)
            use_embedding_fallback: Override instance default for embedding fallback
            return_format: "or_terms" (for BM25) or "expanded_text" (for dense search)
        
        Returns:
            Expanded query string
        """
        if not query or not query.strip():
            return query
        
        start_time = time.time()
        
        # Step 1: Dictionary lookup (fast)
        expanded_terms = self._expand_with_dictionary(query, domains)
        
        # Step 2: Embedding-based fallback if enabled and dictionary found few matches
        use_fallback = use_embedding_fallback if use_embedding_fallback is not None else self.enable_embedding_fallback
        if use_fallback and len(expanded_terms) <= 2:  # Only original query or very few matches
            embedding_terms = self._expand_with_embedding(query, top_k=3)
            expanded_terms.update(embedding_terms)
        
        # Format output
        if return_format == "or_terms":
            # For BM25: "term1 OR term2 OR term3"
            expanded_query = " OR ".join(sorted(expanded_terms))
        elif return_format == "expanded_text":
            # For dense search: "term1 term2 term3" (space-separated)
            expanded_query = " ".join(sorted(expanded_terms))
        else:
            # Default: space-separated
            expanded_query = " ".join(sorted(expanded_terms))
        
        elapsed = time.time() - start_time
        logger.info(f"🔍 Query expansion: '{query[:50]}...' -> {len(expanded_terms)} terms in {elapsed:.3f}s")
        
        return expanded_query
    
    def get_all_legal_terms(self) -> Set[str]:
        """
        Get all legal terms from dictionaries (for query routing).
        
        Returns:
            Set of all legal/domain-specific terms
        """
        all_terms = set()
        for domain_dict in self.domain_dicts.values():
            for synonyms in domain_dict.values():
                all_terms.update(synonyms)
        return all_terms


# Singleton instance
_expander_instance = None

def get_query_expander() -> QueryExpander:
    """Get or create query expander singleton."""
    global _expander_instance
    if _expander_instance is None:
        _expander_instance = QueryExpander()
    return _expander_instance


