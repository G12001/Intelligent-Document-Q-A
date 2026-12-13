from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models.document import Document
from app.repositories.document_repository import DocumentRepository
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.file_storage_service import FileStorageService
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.vector_store_service import VectorStoreService

from app.core.services import (
    get_hybrid_retrieval_service,
    get_vector_store_service,
)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

document_service = DocumentService()
chunking_service = ChunkingService(1000, 200)
file_storage_service = FileStorageService()

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    vector_store_service: VectorStoreService = Depends(
        get_vector_store_service),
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

    repository = DocumentRepository(db)
    document = None

    try:
        # 1. Save physical file via FileStorageService
        file_details = await file_storage_service.save_file(file)

        if file_details["file_size"] == 0:
            file_storage_service.delete_file(file_details["storage_filename"])
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        # 2. Create PostgreSQL record with UPLOADED status
        document = Document(
            filename=file.filename,
            storage_filename=file_details["storage_filename"],
            storage_path=file_details["storage_path"],
            file_type=extension.lstrip("."),
            file_size=file_details["file_size"],
            status="UPLOADED"
        )
        document = repository.create(document)
        document_id = str(document.id)

        # 3. Update status to PROCESSING before extraction
        repository.update_status(document, "PROCESSING")

        # 4. Extract text from the saved file
        file_path = file_details["storage_path"]
        if extension == ".pdf":
            extracted = document_service.extract_pdf(file_path)
        else:
            extracted = document_service.extract_docx(file_path)

        # 5. Generate chunks using the PostgreSQL document UUID
        chunks = chunking_service.create_chunks(
            document=extracted,
            document_id=document_id
        )

        # 6. Index chunks in ChromaDB and mark document READY
        stored_count = vector_store_service.add_chunks(chunks)

        # 7. Refresh BM25 index
        hybrid_retrieval_service.refresh_index()

        repository.update_processing_details(
            document=document,
            total_pages=extracted.total_pages,
            total_chunks=stored_count
        )

        return {
            "message": "Document processed successfully",
            "document_id": document_id,
            "filename": document.filename,
            "status": document.status,
            "total_pages": extracted.total_pages,
            "total_chunks": len(chunks),
            "stored_chunks": stored_count
        }

    except HTTPException:
        raise

    except Exception as e:
        if document is not None:

            try:
                vector_store_service.delete_document_vectors(
                    str(document.id)
                )

                hybrid_retrieval_service.refresh_index()

            except Exception as cleanup_error:
                print("Cleanup failed:", cleanup_error)

            repository.update_status(document, "FAILED")

        raise HTTPException(
            status_code=500,
            detail="Document processing failed"
        )

    finally:
        await file.close()
