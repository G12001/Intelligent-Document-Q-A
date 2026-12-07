from fastapi import APIRouter, HTTPException, Depends

from app.schemas.search import (
    SearchRequest,
    SearchResponse
)

from app.services.vector_store_service import VectorStoreService

router = APIRouter(
    prefix="/search",
    tags=["Search"]
)

vector_store_service = VectorStoreService()


@router.post("/", response_model=SearchResponse)
def search_documents(request: SearchRequest = Depends()):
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
        print(f"Error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Document search failed"
        )
