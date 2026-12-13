from threading import RLock

from app.services.hybrid_retrieval_service import (
    HybridRetrievalService
)
from app.services.vector_store_service import (
    VectorStoreService
)

_lock = RLock()
_vector_store_service: VectorStoreService | None = None
_hybrid_retrieval_service: HybridRetrievalService | None = None


def get_vector_store_service() -> VectorStoreService:
    """Return the lazily created shared VectorStoreService singleton."""
    global _vector_store_service
    if _vector_store_service is None:
        with _lock:
            if _vector_store_service is None:
                _vector_store_service = VectorStoreService()
    return _vector_store_service


def get_hybrid_retrieval_service() -> HybridRetrievalService:
    """Return the lazily created shared HybridRetrievalService singleton."""
    global _hybrid_retrieval_service
    if _hybrid_retrieval_service is None:
        with _lock:
            if _hybrid_retrieval_service is None:
                _hybrid_retrieval_service = HybridRetrievalService(
                    vector_store_service=get_vector_store_service()
                )
    return _hybrid_retrieval_service
