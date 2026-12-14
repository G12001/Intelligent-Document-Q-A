from fastapi import APIRouter, HTTPException, Depends

from app.core.logging import get_logger, log_exception
from app.core.services import get_vector_store_service
from app.schemas.search import (
    SearchRequest,
    SearchResponse
)
from app.services.vector_store_service import VectorStoreService

router = APIRouter(
    prefix="/search",
    tags=["Search"]
)
logger = get_logger(__name__)


@router.post("/", response_model=SearchResponse)
def search_documents(
    request: SearchRequest = Depends(),
    vector_store_service: VectorStoreService = Depends(
        get_vector_store_service),
):
    try:
        results = vector_store_service.search_chunks(
            query=request.query,
            k=request.k,
            document_id=request.document_id
        )

        return SearchResponse(
            query=request.query,
            total_results=len(results),
            results=results
        )
    except Exception as e:
        log_exception(
            logger,
            "Document search failed for query=%r",
            e,
            request.query,
        )
        raise HTTPException(
            status_code=500,
            detail="Document search failed"
        )
