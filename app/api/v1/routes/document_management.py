
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from sqlalchemy.orm import Session

from app.core.logging import get_logger, log_exception
from app.db.database import get_db

from app.services.document_management_service import DocumentManagementService

from app.schemas.document_management import (
    DocumentResponse,
    DocumentListResponse,
    DocumentDeleteResponse
)


router = APIRouter(
    prefix="/documents",
    tags=["Document Management"]
)
logger = get_logger(__name__)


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
):

    service = DocumentManagementService(db)

    try:
        return service.delete_document(document_id)

    except ValueError as e:
        logger.warning(
            "Document not found during deletion document_id=%s: %s",
            document_id,
            e,
        )

        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except Exception as exception:
        log_exception(
            logger,
            "Failed to delete document document_id=%s",
            exception,
            document_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to delete document"
        )
