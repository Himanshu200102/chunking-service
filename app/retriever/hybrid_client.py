"""Hybrid client that combines OpenSearch and LanceDB for dual-storage retrieval."""
import logging
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict
import time

from app.retriever.opensearch_client import OpenSearchClient
from app.retriever.lancedb_client import LanceDBClient
from app.retriever.models import ChunkResult

logger = logging.getLogger(__name__)

# Try to import cross-encoder for reranking (optional)
# CrossEncoder is available in sentence-transformers package
try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False
    logger.warning("CrossEncoder not available. Reranking will be skipped. Ensure sentence-transformers is installed.")

# Import query expansion and routing
try:
    from app.retriever.query_expander import get_query_expander
    from app.retriever.query_router import get_query_router
    from app.retriever.label_normalizer import get_label_normalizer
    from app.retriever.colbert_reranker import get_colbert_reranker
    QUERY_OPTIMIZATION_AVAILABLE = True
except ImportError as e:
    QUERY_OPTIMIZATION_AVAILABLE = False
    logger.warning(f"Query optimization modules not available: {e}")


class HybridClient:
    """
    Hybrid client that uses both OpenSearch (keyword/BM25) and LanceDB (vector similarity).
    
    - Ingests chunks into both databases
    - Retrieves from both and merges results using reciprocal rank fusion (RRF)
    """
    
    def __init__(
        self,
        enable_reranking: bool = True,
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        enable_query_expansion: bool = True,
        enable_query_routing: bool = True
    ):
        """
        Initialize both OpenSearch and LanceDB clients.
        
        Args:
            enable_reranking: Whether to enable cross-encoder reranking (requires cross-encoder library)
            reranker_model: Model name for cross-encoder reranker
            enable_query_expansion: Whether to enable query expansion with synonym dictionaries
            enable_query_routing: Whether to enable query routing (simple vs complex path)
        """
        self.opensearch_client = OpenSearchClient()
        self.lancedb_client = LanceDBClient()
        self.enable_reranking = enable_reranking and CROSS_ENCODER_AVAILABLE
        self.reranker_model = reranker_model
        self._reranker = None
        self._reranker_loading = False  # Flag to prevent concurrent loads
        
        # Query optimization
        self.enable_query_expansion = enable_query_expansion and QUERY_OPTIMIZATION_AVAILABLE
        self.enable_query_routing = enable_query_routing and QUERY_OPTIMIZATION_AVAILABLE
        self.enable_label_normalization = True and QUERY_OPTIMIZATION_AVAILABLE
        self.enable_colbert_for_legal = True and QUERY_OPTIMIZATION_AVAILABLE
        self._query_expander = None
        self._query_router = None
        self._label_normalizer = None
        self._colbert_reranker = None
        
        if self.enable_reranking:
            logger.info(f"✅ Reranking enabled with model: {reranker_model}")
        else:
            logger.info("⚠️  Reranking disabled (cross-encoder not available or disabled)")
        
        if self.enable_query_expansion:
            logger.info("✅ Query expansion enabled")
        if self.enable_query_routing:
            logger.info("✅ Query routing enabled")
        if self.enable_label_normalization:
            logger.info("✅ Label normalization enabled")
        if self.enable_colbert_for_legal:
            logger.info("✅ ColBERT reranking enabled for legal queries")
        
        logger.info("Initialized HybridClient with OpenSearch and LanceDB")
    
    def ingest_chunks(
        self,
        projectid: str,
        fileid: str,
        file_version_id: str,
        chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Ingest chunks into both OpenSearch and LanceDB.
        
        Returns combined results from both operations.
        """
        try:
            # Ingest into OpenSearch
            opensearch_result = self.opensearch_client.ingest_chunks(
                projectid=projectid,
                fileid=fileid,
                file_version_id=file_version_id,
                chunks=chunks
            )
            
            # Ingest into LanceDB
            lancedb_result = self.lancedb_client.ingest_chunks(
                projectid=projectid,
                fileid=fileid,
                file_version_id=file_version_id,
                chunks=chunks
            )
            
            # Combine results
            total_indexed = opensearch_result.get("indexed", 0)
            total_errors = opensearch_result.get("errors", []) + lancedb_result.get("errors", [])
            
            return {
                "success": True,
                "indexed": total_indexed,
                "opensearch": opensearch_result,
                "lancedb": lancedb_result,
                "errors": total_errors
            }
            
        except Exception as e:
            logger.error(f"Error ingesting chunks into hybrid storage: {e}")
            raise
    
    def _get_query_expander(self):
        """Lazy-load query expander."""
        if self._query_expander is None and self.enable_query_expansion:
            try:
                self._query_expander = get_query_expander()
            except Exception as e:
                logger.error(f"Failed to load query expander: {e}")
                self.enable_query_expansion = False
        return self._query_expander
    
    def _get_query_router(self):
        """Lazy-load query router."""
        if self._query_router is None and self.enable_query_routing:
            try:
                # Get legal terms from expander if available
                legal_terms = None
                if self.enable_query_expansion:
                    expander = self._get_query_expander()
                    if expander:
                        legal_terms = expander.get_all_legal_terms()
                self._query_router = get_query_router(legal_terms=legal_terms)
            except Exception as e:
                logger.error(f"Failed to load query router: {e}")
                self.enable_query_routing = False
        return self._query_router
    
    def _get_label_normalizer(self):
        """Lazy-load label normalizer."""
        if self._label_normalizer is None and self.enable_label_normalization:
            try:
                self._label_normalizer = get_label_normalizer()
            except Exception as e:
                logger.error(f"Failed to load label normalizer: {e}")
                self.enable_label_normalization = False
        return self._label_normalizer
    
    def _get_colbert_reranker(self):
        """Lazy-load ColBERT reranker."""
        if self._colbert_reranker is None and self.enable_colbert_for_legal:
            try:
                self._colbert_reranker = get_colbert_reranker()
            except Exception as e:
                logger.error(f"Failed to load ColBERT reranker: {e}")
                self.enable_colbert_for_legal = False
        return self._colbert_reranker
    
    def _is_legal_query(self, query: str) -> bool:
        """Check if query is legal-domain."""
        if not self.enable_query_routing:
            return False
        router = self._get_query_router()
        if router and router.legal_terms:
            query_lower = query.lower()
            for term in router.legal_terms:
                if term.lower() in query_lower:
                    return True
        return False
    
    def _search_simple_path(
        self,
        query: str,
        projectid: Optional[str] = None,
        fileid: Optional[str] = None,
        max_results: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[ChunkResult]:
        """
        Simple/fast retrieval path: Vector search only (no reranking, no section grouping, no MMR).
        
        This is optimized for simple queries that need fast responses.
        
        Args:
            query: Search query (already expanded if expansion enabled)
            projectid: Optional project ID filter
            fileid: Optional file ID filter
            max_results: Maximum number of results
            filters: Additional filters
        
        Returns:
            Top results from vector search
        """
        simple_start = time.time()
        logger.info(f"⚡ Simple path: Vector search only for '{query[:50]}...'")
        
        try:
            # Simple path: Just vector search (LanceDB)
            # Retrieve slightly more to account for filtering
            retrieve_count = min(max_results * 2, 20)  # Cap at 20 for speed
            
            results = self.lancedb_client.search_chunks(
                query=query,
                projectid=projectid,
                fileid=fileid,
                max_results=retrieve_count,
                filters=filters
            )
            
            # Take top max_results
            final_results = results[:max_results]
            
            simple_time = time.time() - simple_start
            logger.info(f"⚡ Simple path complete: {len(final_results)} results in {simple_time:.3f}s")
            
            return final_results
            
        except Exception as e:
            logger.error(f"❌ Error in simple path search: {e}", exc_info=True)
            # Fallback to OpenSearch only
            logger.warning("Falling back to OpenSearch only")
            return self.opensearch_client.search_chunks(
                query=query,
                projectid=projectid,
                fileid=fileid,
                max_results=max_results,
                filters=filters
            )
    
    def search_chunks(
        self,
        query: str,
        projectid: Optional[str] = None,
        fileid: Optional[str] = None,
        max_results: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        fusion_k: int = 60,
        enable_reranking: Optional[bool] = None,
        enable_section_grouping: bool = True,
        enable_mmr: bool = True,
        mmr_lambda: float = 0.5,
        force_complex_path: bool = False
    ) -> List[ChunkResult]:
        """
        Advanced hybrid search with query expansion, routing, reranking, section grouping, and diversity.
        
        Pipeline:
        0. Query Expansion: Expand query with domain synonyms
        1. Query Routing: Determine simple (fast) or complex (full) path
        2a. Simple Path: Vector search only → top results (fast)
        2b. Complex Path: Full hybrid pipeline:
            - Dense retrieval (LanceDB): 60 candidates (dataroom-wide) or 40 (single-file)
            - Sparse retrieval (OpenSearch): 30 candidates (dataroom-wide) or 20 (single-file)
            - RRF Fusion: Merge and rank candidates
            - Cross-encoder reranking: Fine-grained relevance scoring (optional)
            - Section grouping: Top 1-3 chunks per section
            - MMR diversity: Ensure diverse results (optional)
        
        Args:
            query: Search query text
            projectid: Optional project ID filter
            fileid: Optional file ID filter (None = dataroom-wide, set = single-file)
            max_results: Maximum number of final results to return
            filters: Additional filters
            fusion_k: RRF constant (higher = more weight to top results)
            enable_reranking: Override default reranking setting (None = use instance default)
            enable_section_grouping: Group chunks by section and keep top 1-3 per section
            enable_mmr: Apply Maximal Marginal Relevance for diversity
            mmr_lambda: MMR lambda parameter (0.0 = pure relevance, 1.0 = pure diversity)
            force_complex_path: Force complex path even if query is simple (for testing)
        
        Returns:
            Final ranked and diverse results
        """
        pipeline_start = time.time()
        original_query = query
        
        try:
            # Step -1: Label Normalization (before expansion)
            if self.enable_label_normalization:
                try:
                    normalizer = self._get_label_normalizer()
                    if normalizer:
                        # Detect domain from query or use all domains
                        # For now, check all domains
                        # Use try-except to prevent blocking if normalization fails
                        normalized_query = normalizer.normalize_query(query)
                        if normalized_query != query:
                            query = normalized_query
                            logger.info(f"🔤 Query normalized: '{original_query[:50]}...' -> '{query[:50]}...'")
                except Exception as e:
                    logger.warning(f"Label normalization failed, continuing with original query: {e}")
                    # Continue with original query if normalization fails
            
            # Step 0: Query Expansion
            if self.enable_query_expansion:
                expander = self._get_query_expander()
                if expander:
                    # Expand query for BM25 (OR terms) and dense search (expanded text)
                    expanded_query_bm25 = expander.expand(query, return_format="or_terms")
                    expanded_query_dense = expander.expand(query, return_format="expanded_text")
                    logger.info(f"🔍 Query expanded: '{query[:50]}...' -> BM25: '{expanded_query_bm25[:100]}...'")
                    # Use expanded queries
                    query_bm25 = expanded_query_bm25
                    query_dense = expanded_query_dense
                else:
                    query_bm25 = query
                    query_dense = query
            else:
                query_bm25 = query
                query_dense = query
            
            # Step 1: Query Routing
            use_simple_path = False
            if self.enable_query_routing and not force_complex_path:
                router = self._get_query_router()
                if router:
                    use_simple_path = router.is_simple(original_query)
                    if use_simple_path:
                        logger.info(f"🟢 Using SIMPLE path for query: '{original_query[:50]}...'")
                    else:
                        logger.info(f"🔴 Using COMPLEX path for query: '{original_query[:50]}...'")
            
            # Step 2a: Simple Path (fast vector search only)
            if use_simple_path:
                return self._search_simple_path(
                    query=query_dense,  # Use expanded query for dense search
                    projectid=projectid,
                    fileid=fileid,
                    max_results=max_results,
                    filters=filters
                )
            
            # Step 2b: Complex Path (full hybrid pipeline)
            # Determine retrieval numbers based on query type
            is_single_file = fileid is not None
            if is_single_file:
                N_dense = 40  # Single-file: 40 dense candidates
                N_sparse = 20  # Single-file: 20 sparse candidates
                logger.info(f"🔍 Single-file search: Retrieving {N_dense} dense + {N_sparse} sparse candidates")
            else:
                N_dense = 60  # Dataroom-wide: 60 dense candidates
                N_sparse = 30  # Dataroom-wide: 30 sparse candidates
                logger.info(f"🔍 Dataroom-wide search: Retrieving {N_dense} dense + {N_sparse} sparse candidates")
            
            # Step 1: Dense retrieval (LanceDB) - use expanded query
            dense_start = time.time()
            lancedb_results = self.lancedb_client.search_chunks(
                query=query_dense,  # Use expanded query for dense search
                projectid=projectid,
                fileid=fileid,
                max_results=N_dense,
                filters=filters
            )
            dense_time = time.time() - dense_start
            logger.info(f"📊 Dense retrieval (LanceDB): {len(lancedb_results)} candidates in {dense_time:.3f}s")
            
            # Step 2: Sparse retrieval (OpenSearch) - use expanded query with OR terms
            sparse_start = time.time()
            opensearch_results = self.opensearch_client.search_chunks(
                query=query_bm25,  # Use expanded query with OR terms for BM25
                projectid=projectid,
                fileid=fileid,
                max_results=N_sparse,
                filters=filters
            )
            sparse_time = time.time() - sparse_start
            logger.info(f"📊 Sparse retrieval (OpenSearch): {len(opensearch_results)} candidates in {sparse_time:.3f}s")
            
            # Step 3: RRF Fusion
            fusion_start = time.time()
            # Get more candidates for reranking (if enabled)
            fusion_max = 200 if (enable_reranking if enable_reranking is not None else self.enable_reranking) else max_results * 2
            merged_results = self._merge_results_rrf(
                opensearch_results,
                lancedb_results,
                max_results=fusion_max,
                fusion_k=fusion_k
            )
            fusion_time = time.time() - fusion_start
            logger.info(f"🔄 RRF Fusion: {len(merged_results)} candidates in {fusion_time:.3f}s")
            
            # Step 3.5: Reranker Gating (check if we can skip expensive reranking)
            rerank_enabled = enable_reranking if enable_reranking is not None else self.enable_reranking
            should_skip_reranking = False
            
            if rerank_enabled and len(merged_results) > 0:
                # Compute fast scores and check threshold
                top_score, fast_scores = self._compute_fast_scores(
                    merged_results,
                    opensearch_results,
                    lancedb_results
                )
                
                # Threshold: if top score is high enough, skip reranking
                reranker_gating_threshold = 0.85  # Configurable threshold
                if top_score >= reranker_gating_threshold:
                    should_skip_reranking = True
                    logger.info(f"🚪 Reranker gating: Top score {top_score:.3f} >= {reranker_gating_threshold}, skipping reranking")
                    # Update scores with fast scores
                    for i, chunk in enumerate(merged_results[:max_results]):
                        if i < len(fast_scores):
                            chunk.score = fast_scores[i]
                else:
                    logger.info(f"🚪 Reranker gating: Top score {top_score:.3f} < {reranker_gating_threshold}, proceeding with reranking")
            
            # Step 4: Reranking (Cross-encoder or ColBERT, unless gated)
            if rerank_enabled and len(merged_results) > 0 and not should_skip_reranking:
                rerank_start = time.time()
                # Determine reranking top-K based on query type
                rerank_top_k = 25 if is_single_file else 30
                # Limit candidates before reranking to speed up (rerank top 50-60, then take top-K)
                max_candidates_for_rerank = 50 if is_single_file else 60
                candidates_to_rerank = merged_results[:max_candidates_for_rerank]
                logger.info(f"🎯 Reranking top {len(candidates_to_rerank)} candidates (from {len(merged_results)} total)")
                
                # Choose reranking method: ColBERT for legal queries, Cross-encoder for others
                use_colbert = False
                colbert_reranker = None
                
                if self.enable_colbert_for_legal and self._is_legal_query(original_query):
                    try:
                        colbert_reranker = self._get_colbert_reranker()
                        if colbert_reranker:
                            # Check if model is available (not loading)
                            model = colbert_reranker._get_model()
                            if model and model != "loading":
                                use_colbert = True
                                logger.info("🔍 Using ColBERT reranking for legal query")
                            else:
                                logger.info("⏳ ColBERT model still loading (first time), using cross-encoder for this request")
                                logger.info("   (ColBERT will be available after model finishes loading)")
                    except Exception as e:
                        logger.warning(f"ColBERT reranker check failed: {e}, using cross-encoder")
                
                if use_colbert and colbert_reranker:
                    try:
                        reranked_results = colbert_reranker.rerank(
                            query=original_query,
                            candidates=candidates_to_rerank,
                            top_k=rerank_top_k
                        )
                        rerank_time = time.time() - rerank_start
                        logger.info(f"🔍 ColBERT reranking: {len(reranked_results)} candidates in {rerank_time:.3f}s")
                    except Exception as e:
                        logger.error(f"ColBERT reranking failed: {e}, falling back to cross-encoder")
                        use_colbert = False
                
                if not use_colbert:
                    reranked_results = self._rerank_with_cross_encoder(
                        query=original_query,  # Use original query for reranking (not expanded)
                        candidates=candidates_to_rerank,
                        top_k=rerank_top_k
                    )
                    rerank_time = time.time() - rerank_start
                    logger.info(f"🎯 Cross-encoder reranking: {len(reranked_results)} candidates in {rerank_time:.3f}s")
                
                merged_results = reranked_results
            else:
                logger.info("⏭️  Reranking skipped (disabled or no candidates)")
            
            # Step 5: Section grouping (optional)
            if enable_section_grouping and len(merged_results) > 0:
                grouping_start = time.time()
                grouped_results = self._group_by_section(
                    candidates=merged_results,
                    max_per_section=3
                )
                grouping_time = time.time() - grouping_start
                logger.info(f"📁 Section grouping: {len(grouped_results)} candidates in {grouping_time:.3f}s")
                merged_results = grouped_results
            
            # Step 6: MMR diversity (optional)
            if enable_mmr and len(merged_results) > max_results:
                mmr_start = time.time()
                diverse_results = self._mmr_diversity(
                    query=original_query,  # Use original query for MMR (not expanded)
                    candidates=merged_results,
                    top_k=max_results,
                    lambda_param=mmr_lambda
                )
                mmr_time = time.time() - mmr_start
                logger.info(f"🌈 MMR diversity: {len(diverse_results)} final candidates in {mmr_time:.3f}s")
                merged_results = diverse_results
            else:
                # Just take top max_results
                merged_results = merged_results[:max_results]
            
            total_time = time.time() - pipeline_start
            logger.info(
                f"✅ Pipeline complete: {len(merged_results)} final results in {total_time:.3f}s "
                f"(dense={dense_time:.3f}s, sparse={sparse_time:.3f}s, fusion={fusion_time:.3f}s)"
            )
            
            return merged_results
            
        except Exception as e:
            logger.error(f"❌ Error in hybrid search pipeline: {e}", exc_info=True)
            # Fallback to OpenSearch only if LanceDB fails
            logger.warning("Falling back to OpenSearch only")
            return self.opensearch_client.search_chunks(
                query=original_query,  # Use original query in fallback
                projectid=projectid,
                fileid=fileid,
                max_results=max_results,
                filters=filters
            )
    
    def _merge_results_rrf(
        self,
        opensearch_results: List[ChunkResult],
        lancedb_results: List[ChunkResult],
        max_results: int = 10,
        fusion_k: int = 60
    ) -> List[ChunkResult]:
        """
        Merge results from OpenSearch and LanceDB using Reciprocal Rank Fusion (RRF).
        
        RRF score = sum(1 / (k + rank)) for each result set
        Higher RRF score = better overall ranking
        """
        # Build maps: chunk_ref -> (rank, result)
        opensearch_map = {}
        lancedb_map = {}
        
        for rank, result in enumerate(opensearch_results, start=1):
            opensearch_map[result.chunk_ref] = (rank, result)
        
        for rank, result in enumerate(lancedb_results, start=1):
            lancedb_map[result.chunk_ref] = (rank, result)
        
        # Get all unique chunk_refs
        all_chunk_refs = set(opensearch_map.keys()) | set(lancedb_map.keys())
        
        # Calculate RRF scores
        rrf_scores = {}
        merged_results_map = {}
        
        for chunk_ref in all_chunk_refs:
            rrf_score = 0.0
            
            # Add OpenSearch contribution
            if chunk_ref in opensearch_map:
                rank, result = opensearch_map[chunk_ref]
                rrf_score += 1.0 / (fusion_k + rank)
                merged_results_map[chunk_ref] = result
            
            # Add LanceDB contribution
            if chunk_ref in lancedb_map:
                rank, result = lancedb_map[chunk_ref]
                rrf_score += 1.0 / (fusion_k + rank)
                # Use LanceDB result if OpenSearch doesn't have it, or prefer the one with better individual score
                if chunk_ref not in merged_results_map:
                    merged_results_map[chunk_ref] = result
                else:
                    # Prefer result with higher individual score
                    existing_score = merged_results_map[chunk_ref].score
                    if result.score > existing_score:
                        merged_results_map[chunk_ref] = result
            
            rrf_scores[chunk_ref] = rrf_score
        
        # Sort by RRF score (descending)
        sorted_chunks = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Build final results with updated scores
        final_results = []
        for chunk_ref, rrf_score in sorted_chunks[:max_results]:
            result = merged_results_map[chunk_ref]
            # Update score to RRF score (normalized to 0-1 range)
            # RRF scores are typically small, so we normalize them
            normalized_score = min(1.0, rrf_score * 10)  # Scale up for readability
            result.score = normalized_score
            final_results.append(result)
        
        return final_results
    
    def _compute_fast_scores(
        self,
        merged_results: List[ChunkResult],
        opensearch_results: List[ChunkResult],
        lancedb_results: List[ChunkResult]
    ) -> Tuple[float, List[float]]:
        """
        Compute fast combined scores for reranker gating.
        
        Formula: fast_score = 0.6 * dense_score + 0.4 * bm25_score + metadata_bonus
        
        Args:
            merged_results: Results after RRF fusion
            opensearch_results: Original BM25 results
            lancedb_results: Original dense results
        
        Returns:
            (top_score, list of fast_scores for all candidates)
        """
        # Build score maps for fast lookup
        opensearch_scores = {r.chunk_ref: r.score for r in opensearch_results}
        lancedb_scores = {r.chunk_ref: r.score for r in lancedb_results}
        
        fast_scores = []
        
        for chunk in merged_results:
            # Get individual scores (normalize to 0-1 if needed)
            dense_score = lancedb_scores.get(chunk.chunk_ref, 0.0)
            bm25_score = opensearch_scores.get(chunk.chunk_ref, 0.0)
            
            # Normalize scores if they're not already in 0-1 range
            # Assuming scores are already normalized, but ensure they're in valid range
            dense_score = max(0.0, min(1.0, dense_score))
            bm25_score = max(0.0, min(1.0, bm25_score))
            
            # Metadata bonus (boost for exact matches, title matches, etc.)
            metadata_bonus = 0.0
            
            # Check for metadata-based bonuses
            if chunk.metadata:
                # Bonus for tables/figures if query mentions them
                if chunk.object_type in ['table', 'figure']:
                    metadata_bonus += 0.05
            
            # Check section path matches (title/heading matches)
            if chunk.section_path:
                # Simple heuristic: if section path is short, it's likely a main heading
                if len(chunk.section_path) <= 2:
                    metadata_bonus += 0.03
            
            # Combined fast score
            fast_score = 0.6 * dense_score + 0.4 * bm25_score + metadata_bonus
            fast_score = min(1.0, fast_score)  # Cap at 1.0
            
            fast_scores.append(fast_score)
        
        # Get top score
        top_score = max(fast_scores) if fast_scores else 0.0
        
        return top_score, fast_scores
    
    def _get_reranker(self):
        """Lazy-load cross-encoder reranker model."""
        if self._reranker is None and self.enable_reranking and not self._reranker_loading:
            try:
                self._reranker_loading = True  # Set flag to prevent concurrent loads
                logger.info(f"Loading cross-encoder reranker: {self.reranker_model}")
                logger.info("⚠️  First-time model download may take 1-2 minutes. Please wait...")
                
                # Try loading with different methods to avoid meta tensor issues
                # This is a workaround for PyTorch meta tensor errors with sentence-transformers
                import torch
                
                # Method 1: Try with explicit device parameter (most reliable)
                try:
                    device = 'cpu'  # Use CPU to avoid GPU meta tensor issues
                    self._reranker = CrossEncoder(self.reranker_model, device=device)
                    logger.info(f"✅ Loaded reranker with explicit device={device}")
                except NotImplementedError as e1:
                    # Handle meta tensor error specifically
                    if "meta tensor" in str(e1).lower() or "Cannot copy out of meta tensor" in str(e1):
                        logger.warning(f"⚠️  Meta tensor error detected: {e1}")
                        logger.warning("   This usually indicates:")
                        logger.warning("   1. Incomplete/corrupted model download")
                        logger.warning("   2. Version incompatibility (sentence-transformers 5.x + PyTorch 2.3.x)")
                        logger.warning("   Solution: Clear model cache and re-download, or update packages")
                        logger.warning("   For now, reranking will be disabled.")
                        raise e1  # Re-raise to trigger graceful fallback
                    else:
                        raise e1
                except Exception as e1:
                    # Other errors - try without device parameter
                    logger.debug(f"Method 1 failed (device parameter): {e1}")
                    try:
                        self._reranker = CrossEncoder(self.reranker_model)
                        logger.info("✅ Loaded reranker without device parameter")
                    except NotImplementedError as e2:
                        # Meta tensor error again
                        if "meta tensor" in str(e2).lower() or "Cannot copy out of meta tensor" in str(e2):
                            logger.warning(f"⚠️  Meta tensor error persists: {e2}")
                            raise e2
                        else:
                            raise e2
                    except Exception as e2:
                        # Other errors - try with trust_remote_code as last resort
                        logger.debug(f"Method 2 failed: {e2}")
                        try:
                            self._reranker = CrossEncoder(
                                self.reranker_model,
                                trust_remote_code=True
                            )
                            logger.info("✅ Loaded reranker with trust_remote_code=True")
                        except Exception as e3:
                            logger.error(f"All loading methods failed. Last error: {e3}")
                            raise e3
                
                logger.info(f"✅ Loaded reranker: {self.reranker_model}")
                self._reranker_loading = False
            except Exception as e:
                logger.error(f"❌ Failed to load reranker: {e}", exc_info=True)
                logger.warning("⚠️  Reranking will be disabled. Continuing without reranking...")
                logger.warning("💡 Tip: This might be a PyTorch/sentence-transformers version issue. Try updating packages.")
                self.enable_reranking = False
                self._reranker = None
                self._reranker_loading = False
                # Don't raise - gracefully fall back to no reranking
                return None
        elif self._reranker_loading:
            # Model is currently being loaded by another request
            logger.debug("Reranker is still loading, skipping reranking for this request")
            return None
        return self._reranker
    
    def _rerank_with_cross_encoder(
        self,
        query: str,
        candidates: List[ChunkResult],
        top_k: int = 30
    ) -> List[ChunkResult]:
        """
        Rerank candidates using cross-encoder for fine-grained relevance scoring.
        
        Args:
            query: Search query
            candidates: List of candidate chunks
            top_k: Number of top candidates to return after reranking
        
        Returns:
            Top-K reranked candidates
        """
        if not self.enable_reranking or len(candidates) == 0:
            return candidates[:top_k]
        
        try:
            reranker = self._get_reranker()
            if reranker is None:
                logger.warning("Reranker not available, skipping reranking")
                return candidates[:top_k]
            
            # Prepare query-chunk pairs for reranking
            # Limit text length to speed up reranking (first 512 chars should be enough)
            pairs = [(query, chunk.text[:512]) for chunk in candidates]
            
            # Get reranking scores (batch processing with smaller batches for CPU)
            logger.info(f"🔄 Reranking {len(pairs)} candidate pairs in batches...")
            batch_size = 16  # Smaller batches for CPU inference
            scores = []
            for i in range(0, len(pairs), batch_size):
                batch = pairs[i:i + batch_size]
                batch_scores = reranker.predict(batch)
                scores.extend(batch_scores)
                if (i // batch_size + 1) % 5 == 0:  # Log every 5 batches
                    logger.info(f"   Processed {min(i + batch_size, len(pairs))}/{len(pairs)} pairs...")
            logger.info(f"   ✅ Completed reranking all {len(pairs)} pairs")
            
            # Sort by reranking score (descending)
            scored_candidates = list(zip(candidates, scores))
            scored_candidates.sort(key=lambda x: x[1], reverse=True)
            
            # Update scores and return top-K
            reranked = []
            for chunk, rerank_score in scored_candidates[:top_k]:
                # Update chunk score with reranking score (normalize to 0-1)
                chunk.score = float(rerank_score)
                reranked.append(chunk)
            
            logger.info(f"✅ Reranked {len(reranked)} candidates (top score: {reranked[0].score:.4f})")
            return reranked
            
        except Exception as e:
            logger.error(f"❌ Error in reranking: {e}", exc_info=True)
            logger.warning("Falling back to original ranking")
            return candidates[:top_k]
    
    def _group_by_section(
        self,
        candidates: List[ChunkResult],
        max_per_section: int = 3
    ) -> List[ChunkResult]:
        """
        Group chunks by (fileid, section_path) and keep top N per section.
        
        This reduces redundancy by ensuring we don't have too many chunks
        from the same section.
        
        Args:
            candidates: List of candidate chunks (already sorted by score)
            max_per_section: Maximum chunks to keep per section
        
        Returns:
            Grouped and filtered candidates
        """
        if len(candidates) == 0:
            return candidates
        
        # Group by (fileid, section_path)
        section_groups = defaultdict(list)
        for chunk in candidates:
            # Create section key from fileid and section_path
            section_key = (
                chunk.fileid,
                tuple(chunk.section_path) if chunk.section_path else ("",)
            )
            section_groups[section_key].append(chunk)
        
        logger.info(f"📁 Grouped {len(candidates)} candidates into {len(section_groups)} sections")
        
        # Keep top max_per_section chunks per section
        grouped_results = []
        for section_key, section_chunks in section_groups.items():
            # Chunks are already sorted by score, so just take top N
            top_chunks = section_chunks[:max_per_section]
            grouped_results.extend(top_chunks)
            if len(section_chunks) > max_per_section:
                logger.debug(
                    f"Section {section_key}: kept {max_per_section}/{len(section_chunks)} chunks "
                    f"(top score: {top_chunks[0].score:.4f})"
                )
        
        # Re-sort by score (since we may have changed order)
        grouped_results.sort(key=lambda x: x.score, reverse=True)
        
        logger.info(f"📁 Section grouping: {len(grouped_results)} candidates after filtering")
        return grouped_results
    
    def _mmr_diversity(
        self,
        query: str,
        candidates: List[ChunkResult],
        top_k: int = 10,
        lambda_param: float = 0.5
    ) -> List[ChunkResult]:
        """
        Apply Maximal Marginal Relevance (MMR) for diversity.
        
        MMR balances relevance and diversity:
        - lambda = 0.0: Pure relevance (no diversity)
        - lambda = 1.0: Pure diversity (no relevance)
        - lambda = 0.5: Balanced (default)
        
        Args:
            query: Search query (for relevance)
            candidates: List of candidate chunks (sorted by score)
            top_k: Number of diverse results to return
            lambda_param: MMR lambda parameter (0.0 to 1.0)
        
        Returns:
            Top-K diverse candidates
        """
        if len(candidates) == 0 or top_k >= len(candidates):
            return candidates[:top_k]
        
        if lambda_param == 0.0:
            # Pure relevance: just return top-K
            return candidates[:top_k]
        
        try:
            # Simple MMR implementation using text similarity
            from sentence_transformers import SentenceTransformer
            import numpy as np
            
            # Lazy-load embedding model for diversity calculation
            if not hasattr(self, '_diversity_model'):
                logger.info("Loading embedding model for MMR diversity...")
                self._diversity_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
            
            # Embed query and all candidates
            query_embedding = self._diversity_model.encode([query], normalize_embeddings=True)[0]
            candidate_texts = [chunk.text for chunk in candidates]
            candidate_embeddings = self._diversity_model.encode(
                candidate_texts,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            
            # MMR selection
            selected = []
            remaining_indices = set(range(len(candidates)))
            
            # Start with highest relevance chunk
            selected.append(0)
            remaining_indices.remove(0)
            
            # Iteratively select chunks that maximize MMR score
            while len(selected) < top_k and remaining_indices:
                best_mmr_score = -float('inf')
                best_idx = None
                
                for idx in remaining_indices:
                    # Relevance: similarity to query
                    relevance = np.dot(query_embedding, candidate_embeddings[idx])
                    
                    # Diversity: max similarity to already selected chunks
                    if len(selected) > 0:
                        selected_embeddings = candidate_embeddings[selected]
                        similarities = np.dot(selected_embeddings, candidate_embeddings[idx])
                        max_similarity = np.max(similarities) if similarities.size > 0 else 0.0
                    else:
                        max_similarity = 0.0
                    
                    # MMR score: lambda * relevance - (1 - lambda) * diversity
                    mmr_score = lambda_param * relevance - (1 - lambda_param) * max_similarity
                    
                    if mmr_score > best_mmr_score:
                        best_mmr_score = mmr_score
                        best_idx = idx
                
                if best_idx is not None:
                    selected.append(best_idx)
                    remaining_indices.remove(best_idx)
                else:
                    break
            
            # Return selected chunks in order
            diverse_results = [candidates[i] for i in selected]
            logger.info(f"🌈 MMR diversity: Selected {len(diverse_results)} diverse candidates (lambda={lambda_param})")
            return diverse_results
            
        except Exception as e:
            logger.error(f"❌ Error in MMR diversity: {e}", exc_info=True)
            logger.warning("Falling back to top-K by relevance")
            return candidates[:top_k]
    
    def delete_file_chunks(self, projectid: str, fileid: str) -> Dict[str, Any]:
        """Delete all chunks for a specific file from both databases."""
        try:
            opensearch_result = self.opensearch_client.delete_file_chunks(projectid, fileid)
            lancedb_result = self.lancedb_client.delete_file_chunks(projectid, fileid)
            
            return {
                "success": True,
                "opensearch": opensearch_result,
                "lancedb": lancedb_result,
                "total_deleted": opensearch_result.get("deleted", 0) + lancedb_result.get("deleted", 0)
            }
        except Exception as e:
            logger.error(f"Error deleting file chunks: {e}")
            raise
    
    def health_check(self) -> Dict[str, Any]:
        """Check health of both databases."""
        opensearch_health = self.opensearch_client.health_check()
        lancedb_health = self.lancedb_client.health_check()
        
        return {
            "opensearch": opensearch_health,
            "lancedb": lancedb_health,
            "status": "healthy" if (
                opensearch_health.get("status") != "error" and
                lancedb_health.get("status") != "error"
            ) else "degraded"
        }

