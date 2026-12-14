from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.logging import get_logger, log_exception
from app.core.services import (
    get_hybrid_retrieval_service,
    get_vector_store_service,
)
from app.db.database import get_db
from app.services.document_management_service import DocumentManagementService
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.vector_store_service import VectorStoreService

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)
logger = get_logger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    vector_store_service: VectorStoreService = Depends(
        get_vector_store_service
    ),
    hybrid_retrieval_service: HybridRetrievalService = Depends(
        get_hybrid_retrieval_service
    ),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing")

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF & DOCX files are supported"
        )

    service = DocumentManagementService(
        db=db,
        vector_store=vector_store_service,
        hybrid_retrieval_service=hybrid_retrieval_service,
    )

    try:
        return await service.upload_document(file)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        log_exception(
            logger,
            "Document processing failed for filename=%s",
            e,
            file.filename,
        )
        raise HTTPException(
            status_code=500,
            detail="Document processing failed"
        )

    finally:
        await file.close()
