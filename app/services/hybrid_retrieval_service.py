from threading import RLock

from app.services.retrieval_fusion_service import (
    RetrievalFusionService
)

from app.services.vector_store_service import (
    VectorStoreService
)

from app.services.bm25_retriever_service import (
    BM25RetrieverService
)

from app.services.reranking_service import (
    RerankingService
)


class HybridRetrievalService:

    def __init__(
        self,
        vector_store_service: VectorStoreService | None = None,
        bm25_service: BM25RetrieverService | None = None,
        fusion_service: RetrievalFusionService | None = None,
        rerank_service: RerankingService | None = None,
    ):
        self._vector_store_service = vector_store_service
        self.bm25_service = bm25_service or BM25RetrieverService()
        self.fusion_service = fusion_service or RetrievalFusionService()
        self.rerank_service = rerank_service or RerankingService()
        self._index_initialized = False
        self._lock = RLock()

    @property
    def vector_store_service(self) -> VectorStoreService:
        """Lazily initialize the backing VectorStoreService on first use."""
        if self._vector_store_service is None:
            with self._lock:
                if self._vector_store_service is None:
                    self._vector_store_service = VectorStoreService()
        return self._vector_store_service

    def ensure_index(self):
        """Build the BM25 index lazily on first retrieval if not yet built."""
        if not self._index_initialized:
            with self._lock:
                if not self._index_initialized:
                    self.refresh_index()

    def refresh_index(self):
        """Rebuild the BM25 index from ChromaDB chunks."""
        with self._lock:
            chunks = self.vector_store_service.get_all_chunks()
            self.bm25_service.build_index(chunks)
            self._index_initialized = True

    def search(
        self,
        query: str,
        semantic_k: int = 10,
        keyword_k: int = 10,
        final_k: int = 5,
        document_id: str | None = None
    ):
        self.ensure_index()

        # 1. Semantic retrieval
        semantic_results = (
            self.vector_store_service.search_documents(
                query=query,
                k=semantic_k,
                document_id=document_id
            )
        )

        # 2. Keyword retrieval
        keyword_results = self.bm25_service.search(
            query=query,
            k=keyword_k,
            document_id=document_id
        )

        # 3. Combine both result lists
        candidate_k = max(final_k * 2, 10)
        fused_results = (
            self.fusion_service.reciprocal_rank_fusion(
                result_lists=[
                    semantic_results,
                    keyword_results
                ],
                k=60,
                top_n=candidate_k
            )
        )

        # 4. Cross-encoder reranking
        reranked_results = (
            self.rerank_service.rerank(
                query=query,
                documents=fused_results,
                top_k=final_k
            )
        )

        # 5. Convert results to the existing RAG format.
        retrieved_chunks = []

        for document in reranked_results:

            metadata = dict(document.metadata)

            retrieved_chunks.append({
                "content": document.page_content,
                "metadata": metadata,
                "distance": metadata.get("distance"),
                "rrf_score": metadata["rrf_score"],
                "rerank_score": metadata.get("rerank_score")
            })

        return retrieved_chunks
