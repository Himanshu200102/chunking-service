"""Label normalization module for dynamic, domain-agnostic term normalization."""
import logging
import yaml
from typing import Dict, List, Optional, Set, Tuple
from pathlib import Path
import re
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)

# Try to import for embedding similarity
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("SentenceTransformers not available for label normalization embedding similarity.")


class LabelNormalizer:
    """
    Normalizes labels/terms across domains using canonical mappings, fuzzy matching, and embeddings.
    
    Three-pass matching:
    1. Exact match (fast lookup)
    2. Fuzzy match (Levenshtein distance, token overlap)
    3. Embedding similarity (if fuzzy fails)
    """
    
    def __init__(self, enable_embedding_fallback: bool = True):
        """
        Initialize label normalizer.
        
        Args:
            enable_embedding_fallback: Whether to use embedding similarity if fuzzy matching fails
        """
        self.enable_embedding_fallback = enable_embedding_fallback
        self.canonical_labels: Dict[str, Dict[str, List[str]]] = {}  # domain -> canonical -> variants
        self.reverse_map: Dict[str, str] = {}  # variant -> canonical
        self._embedding_model = None
        
        # Load canonical labels from domain dictionaries
        self._load_canonical_labels()
        
        logger.info(f"✅ LabelNormalizer initialized with {len(self.canonical_labels)} domains")
        if SENTENCE_TRANSFORMERS_AVAILABLE and enable_embedding_fallback:
            logger.info("✅ Embedding similarity available for label normalization (will load on first use)")
    
    def _load_canonical_labels(self):
        """Load canonical labels from domain dictionaries."""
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
                        domain_dict = yaml.safe_load(f) or {}
                    
                    self.canonical_labels[domain] = {}
                    for canonical_term, variants in domain_dict.items():
                        # Normalize canonical term (replace underscores with spaces)
                        canonical_normalized = canonical_term.replace('_', ' ').lower()
                        self.canonical_labels[domain][canonical_normalized] = [
                            v.lower() for v in variants
                        ]
                        # Build reverse map
                        for variant in variants:
                            self.reverse_map[variant.lower()] = canonical_normalized
                    
                    logger.info(f"✅ Loaded {len(self.canonical_labels[domain])} canonical labels for {domain}")
                except Exception as e:
                    logger.error(f"❌ Failed to load {domain} labels: {e}")
                    self.canonical_labels[domain] = {}
    
    def _get_embedding_model(self):
        """Lazy-load embedding model for similarity (only when needed)."""
        if self._embedding_model is None and SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                logger.info("Loading embedding model for label normalization (this may take a moment on first use)...")
                # Model loading can be slow, but it's only done when embedding similarity is actually needed
                self._embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("✅ Embedding model loaded for label normalization")
            except Exception as e:
                logger.error(f"❌ Failed to load embedding model: {e}", exc_info=True)
                logger.warning("⚠️  Label normalization will use fuzzy matching only (no embedding similarity)")
                self._embedding_model = None
                # Don't raise - gracefully fall back to fuzzy matching only
        return self._embedding_model
    
    def _fuzzy_match(self, term: str, candidates: List[str], threshold: float = 0.8) -> Optional[Tuple[str, float]]:
        """
        Fuzzy match using Levenshtein distance and token overlap.
        
        Args:
            term: Input term to match
            candidates: List of candidate terms
            threshold: Minimum similarity threshold
        
        Returns:
            (matched_term, score) or None
        """
        best_match = None
        best_score = 0.0
        
        term_lower = term.lower()
        term_tokens = set(term_lower.split())
        
        for candidate in candidates:
            candidate_lower = candidate.lower()
            
            # Token overlap score
            candidate_tokens = set(candidate_lower.split())
            token_overlap = len(term_tokens & candidate_tokens) / max(len(term_tokens), len(candidate_tokens), 1)
            
            # Sequence similarity (Levenshtein-like)
            sequence_similarity = SequenceMatcher(None, term_lower, candidate_lower).ratio()
            
            # Combined score
            combined_score = 0.6 * sequence_similarity + 0.4 * token_overlap
            
            if combined_score > best_score and combined_score >= threshold:
                best_score = combined_score
                best_match = candidate
        
        if best_match:
            return (best_match, best_score)
        return None
    
    def _embedding_similarity(self, term: str, candidates: List[str], top_k: int = 1) -> Optional[Tuple[str, float]]:
        """
        Find most similar candidate using embedding similarity.
        
        Args:
            term: Input term
            candidates: List of candidate terms
            top_k: Number of top matches to return
        
        Returns:
            (matched_term, score) or None
        """
        # Only try embedding similarity if enabled and model is available
        if not self.enable_embedding_fallback:
            return None
        
        model = self._get_embedding_model()
        if not model:
            return None
        
        try:
            # Encode term and candidates (this can be slow, but only called when fuzzy matching fails)
            term_embedding = model.encode([term], normalize_embeddings=True, show_progress_bar=False)[0]
            candidate_embeddings = model.encode(candidates, normalize_embeddings=True, show_progress_bar=False)
            
            # Compute similarities
            import numpy as np
            similarities = np.dot(candidate_embeddings, term_embedding)
            
            # Find best match
            best_idx = np.argmax(similarities)
            best_score = float(similarities[best_idx])
            
            if best_score >= 0.7:  # Threshold for embedding similarity
                return (candidates[best_idx], best_score)
        except Exception as e:
            logger.warning(f"Embedding similarity failed: {e}")
            # Disable embedding fallback if it fails
            self.enable_embedding_fallback = False
        
        return None
    
    def normalize(
        self,
        term: str,
        domain: Optional[str] = None,
        domains: Optional[List[str]] = None
    ) -> Tuple[str, str, float]:
        """
        Normalize a label/term to its canonical form.
        
        Args:
            term: Input term to normalize
            domain: Specific domain to check (None = all domains)
            domains: List of domains to check (None = all domains)
        
        Returns:
            (normalized_term, matched_canonical, confidence_score)
        """
        if not term or not term.strip():
            return term, "", 0.0
        
        term_lower = term.lower().strip()
        
        # Pass 1: Exact match (fast lookup)
        if term_lower in self.reverse_map:
            canonical = self.reverse_map[term_lower]
            logger.debug(f"Exact match: '{term}' -> '{canonical}'")
            return canonical, canonical, 1.0
        
        # Determine domains to check
        domains_to_check = []
        if domain:
            domains_to_check = [domain]
        elif domains:
            domains_to_check = domains
        else:
            domains_to_check = list(self.canonical_labels.keys())
        
        # Pass 2: Fuzzy match
        best_match = None
        best_score = 0.0
        best_canonical = None
        
        for domain_name in domains_to_check:
            if domain_name not in self.canonical_labels:
                continue
            
            domain_labels = self.canonical_labels[domain_name]
            for canonical, variants in domain_labels.items():
                # Check against variants
                fuzzy_result = self._fuzzy_match(term_lower, variants, threshold=0.75)
                if fuzzy_result:
                    matched_variant, score = fuzzy_result
                    if score > best_score:
                        best_score = score
                        best_match = matched_variant
                        best_canonical = canonical
        
        if best_match:
            logger.debug(f"Fuzzy match: '{term}' -> '{best_canonical}' (score: {best_score:.3f})")
            return best_canonical, best_canonical, best_score
        
        # Pass 3: Embedding similarity
        if self.enable_embedding_fallback:
            all_canonicals = []
            for domain_name in domains_to_check:
                if domain_name in self.canonical_labels:
                    all_canonicals.extend(self.canonical_labels[domain_name].keys())
            
            if all_canonicals:
                embedding_result = self._embedding_similarity(term_lower, all_canonicals, top_k=1)
                if embedding_result:
                    matched_canonical, score = embedding_result
                    logger.debug(f"Embedding match: '{term}' -> '{matched_canonical}' (score: {score:.3f})")
                    return matched_canonical, matched_canonical, score
        
        # No match found
        logger.debug(f"No normalization found for: '{term}'")
        return term, "", 0.0
    
    def normalize_query(self, query: str, domain: Optional[str] = None) -> str:
        """
        Normalize all terms in a query.
        
        Args:
            query: Input query text
            domain: Domain to use for normalization
        
        Returns:
            Normalized query
        """
        # Simple approach: normalize individual words/phrases
        # Split query into potential terms (words and phrases)
        words = query.split()
        normalized_words = []
        
        # Try to normalize 2-word and 3-word phrases first
        i = 0
        while i < len(words):
            # Try 3-word phrase
            if i + 2 < len(words):
                phrase = " ".join(words[i:i+3])
                normalized, canonical, score = self.normalize(phrase, domain=domain)
                if score > 0.7:
                    normalized_words.append(normalized)
                    i += 3
                    continue
            
            # Try 2-word phrase
            if i + 1 < len(words):
                phrase = " ".join(words[i:i+2])
                normalized, canonical, score = self.normalize(phrase, domain=domain)
                if score > 0.7:
                    normalized_words.append(normalized)
                    i += 2
                    continue
            
            # Try single word
            normalized, canonical, score = self.normalize(words[i], domain=domain)
            if score > 0.7:
                normalized_words.append(normalized)
            else:
                normalized_words.append(words[i])
            i += 1
        
        normalized_query = " ".join(normalized_words)
        if normalized_query != query:
            logger.info(f"🔤 Query normalized: '{query[:50]}...' -> '{normalized_query[:50]}...'")
        
        return normalized_query


# Singleton instance
_normalizer_instance = None

def get_label_normalizer() -> LabelNormalizer:
    """Get or create label normalizer singleton."""
    global _normalizer_instance
    if _normalizer_instance is None:
        try:
            _normalizer_instance = LabelNormalizer()
        except Exception as e:
            logger.error(f"Failed to create label normalizer: {e}", exc_info=True)
            # Return a minimal instance that won't crash
            _normalizer_instance = LabelNormalizer(enable_embedding_fallback=False)
    return _normalizer_instance

