
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from sqlalchemy.orm import Session

from app.db.database import get_db

from app.services.document_management_service import DocumentManagementService
from app.services.hybrid_retrieval_service import HybridRetrievalService

from app.schemas.document_management import (
    DocumentResponse,
    DocumentListResponse,
    DocumentDeleteResponse
)

from app.core.services import get_hybrid_retrieval_service


router = APIRouter(
    prefix="/documents",
    tags=["Document Management"]
)


@router.get("/", response_model=DocumentListResponse)
def get_documents(
    page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=100),
    status: str | None = None,
    db: Session = Depends(get_db)
):

    service = DocumentManagementService(db)

    return service.get_documents(
        page=page,
        limit=limit,
        status=status
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: UUID,
    db: Session = Depends(get_db)
):

    service = DocumentManagementService(db)

    document = service.get_document(document_id)

    if not document:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    return document


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse
)
def delete_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    hybrid_retrieval_service: HybridRetrievalService = Depends(
        get_hybrid_retrieval_service
    ),
):

    service = DocumentManagementService(db)

    try:
        hybrid_retrieval_service.refresh_index()

        return service.delete_document(document_id)

    except ValueError as e:

        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Failed to delete document"
        )
