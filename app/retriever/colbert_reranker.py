"""ColBERT-style reranker for token-level precision (late interaction)."""
import logging
from typing import List, Tuple
import numpy as np
import threading

logger = logging.getLogger(__name__)

# Try to import sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("SentenceTransformers not available. ColBERT reranking will be disabled.")


class ColBERTReranker:
    """
    ColBERT-style reranker using token-level late interaction.
    
    ColBERT computes token-level similarities between query and document tokens,
    then aggregates them using max similarity (MaxSim) operation.
    
    This is a simplified implementation using sentence transformers for token embeddings.
    """
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """
        Initialize ColBERT reranker.
        
        Args:
            model_name: Sentence transformer model to use for token embeddings
        """
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self._loading_lock = threading.Lock()
        self._loading_thread = None
        
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.warning("ColBERT reranking disabled (sentence-transformers not available)")
    
    def _load_model_background(self):
        """Load model in background thread."""
        try:
            logger.info(f"Loading ColBERT model: {self.model_name} (this may take 10-30 seconds on first download...)")
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"✅ ColBERT model loaded: {self.model_name}")
        except Exception as e:
            logger.error(f"❌ Failed to load ColBERT model: {e}", exc_info=True)
            logger.warning("⚠️  ColBERT reranking will be disabled. Falling back to cross-encoder...")
            self._model = None
    
    def _get_model(self):
        """Lazy-load embedding model (non-blocking)."""
        if self._model is None and SENTENCE_TRANSFORMERS_AVAILABLE:
            with self._loading_lock:
                # Double-check after acquiring lock
                if self._model is None:
                    # Check if loading thread is already running
                    if self._loading_thread is None or not self._loading_thread.is_alive():
                        # Start background loading
                        self._model = "loading"  # Mark as loading
                        self._loading_thread = threading.Thread(
                            target=self._load_model_background,
                            daemon=True
                        )
                        self._loading_thread.start()
                        logger.info("🔄 ColBERT model loading started in background thread")
                    else:
                        # Already loading in another thread
                        self._model = "loading"
        elif self._model == "loading":
            # Model is currently being loaded
            return None
        return self._model
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization (word-level).
        
        In a full ColBERT implementation, this would use BERT tokenizer.
        For now, we use word-level tokens.
        
        Args:
            text: Input text
        
        Returns:
            List of tokens
        """
        # Simple word tokenization
        tokens = text.lower().split()
        # Filter out very short tokens
        tokens = [t for t in tokens if len(t) > 1]
        return tokens
    
    def _compute_token_embeddings(self, tokens: List[str]) -> np.ndarray:
        """
        Compute embeddings for each token.
        
        Args:
            tokens: List of token strings
        
        Returns:
            Array of token embeddings (num_tokens x embedding_dim)
        """
        model = self._get_model()
        if not model:
            raise RuntimeError("Model not available")
        
        # For each token, get its embedding
        # In a full implementation, we'd use BERT's tokenizer and get subword embeddings
        # For now, we embed each token as a single word
        embeddings = model.encode(tokens, normalize_embeddings=True, show_progress_bar=False)
        return np.array(embeddings)
    
    def _maxsim_score(self, query_embeddings: np.ndarray, doc_embeddings: np.ndarray) -> float:
        """
        Compute MaxSim score (ColBERT's aggregation function).
        
        MaxSim: For each query token, find max similarity with any document token,
        then sum over all query tokens.
        
        Args:
            query_embeddings: Query token embeddings (num_query_tokens x dim)
            doc_embeddings: Document token embeddings (num_doc_tokens x dim)
        
        Returns:
            MaxSim score
        """
        # Compute similarity matrix: query_tokens x doc_tokens
        similarity_matrix = np.dot(query_embeddings, doc_embeddings.T)  # (Q, D)
        
        # MaxSim: max similarity for each query token, then sum
        max_similarities = np.max(similarity_matrix, axis=1)  # (Q,)
        maxsim_score = np.sum(max_similarities)  # Scalar
        
        # Normalize by number of query tokens
        normalized_score = maxsim_score / max(len(query_embeddings), 1)
        
        return float(normalized_score)
    
    def rerank(
        self,
        query: str,
        candidates: List,
        top_k: int = 30
    ) -> List:
        """
        Rerank candidates using ColBERT-style token-level late interaction.
        
        Args:
            query: Search query
            candidates: List of candidate chunks (ChunkResult objects)
            top_k: Number of top candidates to return
        
        Returns:
            Reranked list of candidates
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.warning("ColBERT reranking not available, returning original ranking")
            return candidates[:top_k]
        
        if len(candidates) == 0:
            return candidates
        
        try:
            model = self._get_model()
            if not model or model == "loading":
                logger.warning("ColBERT model not available or still loading, returning original ranking")
                return candidates[:top_k]
            
            logger.info(f"🔍 ColBERT reranking {len(candidates)} candidates...")
            
            # Tokenize query
            query_tokens = self._tokenize(query)
            if not query_tokens:
                logger.warning("Empty query tokens, returning original ranking")
                return candidates[:top_k]
            
            # Compute query token embeddings
            query_embeddings = self._compute_token_embeddings(query_tokens)
            
            # Compute scores for each candidate
            scored_candidates = []
            
            for chunk in candidates:
                # Tokenize document text (limit to first 512 chars for speed)
                doc_text = chunk.text[:512]
                doc_tokens = self._tokenize(doc_text)
                
                if not doc_tokens:
                    scored_candidates.append((chunk, 0.0))
                    continue
                
                # Compute document token embeddings
                doc_embeddings = self._compute_token_embeddings(doc_tokens)
                
                # Compute MaxSim score
                maxsim_score = self._maxsim_score(query_embeddings, doc_embeddings)
                
                scored_candidates.append((chunk, maxsim_score))
            
            # Sort by score (descending)
            scored_candidates.sort(key=lambda x: x[1], reverse=True)
            
            # Update scores and return top-K
            reranked = []
            for chunk, score in scored_candidates[:top_k]:
                chunk.score = float(score)
                reranked.append(chunk)
            
            logger.info(f"✅ ColBERT reranked {len(reranked)} candidates (top score: {reranked[0].score:.4f})")
            return reranked
            
        except Exception as e:
            logger.error(f"❌ Error in ColBERT reranking: {e}", exc_info=True)
            logger.warning("Falling back to original ranking")
            return candidates[:top_k]


# Singleton instance
_colbert_instance = None

def get_colbert_reranker() -> ColBERTReranker:
    """Get or create ColBERT reranker singleton."""
    global _colbert_instance
    if _colbert_instance is None:
        _colbert_instance = ColBERTReranker()
    return _colbert_instance

