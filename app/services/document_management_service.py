import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.logging import get_logger, log_exception
from app.core.services import (
    get_hybrid_retrieval_service,
    get_vector_store_service,
)
from app.models.document import Document
from app.repositories.document_repository import DocumentRepository
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.file_storage_service import FileStorageService
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.vector_store_service import VectorStoreService

logger = get_logger(__name__)


class DocumentManagementService:

    def __init__(
        self,
        db: Session,
        vector_store: VectorStoreService | None = None,
        hybrid_retrieval_service: HybridRetrievalService | None = None,
    ):

        self.repository = DocumentRepository(db)
        self.vector_store = vector_store or get_vector_store_service()
        self.file_storage = FileStorageService()
        self.document_service = DocumentService()
        self.chunking_service = ChunkingService(1000, 200)

        # Use the same BM25 index as RAGService and upload route.
        self.hybrid_retrieval_service = (
            hybrid_retrieval_service or get_hybrid_retrieval_service()
        )

    async def upload_document(self, file) -> dict:
        """Store, extract, chunk, index, and record an uploaded PDF or DOCX."""
        extension = Path(file.filename).suffix.lower()
        document = None

        try:
            # 1. Save physical file via FileStorageService
            file_details = await self.file_storage.save_file(file)

            if file_details["file_size"] == 0:
                self.file_storage.delete_file(file_details["storage_filename"])
                raise ValueError("Uploaded file is empty")

            # 2. Create PostgreSQL record with UPLOADED status
            document = Document(
                filename=file.filename,
                storage_filename=file_details["storage_filename"],
                storage_path=file_details["storage_path"],
                file_type=extension.lstrip("."),
                file_size=file_details["file_size"],
                status="UPLOADED",
            )
            document = self.repository.create(document)
            document_id = str(document.id)

            # 3. Update status to PROCESSING before extraction
            self.repository.update_status(document, "PROCESSING")

            # 4. Extract text from the saved file
            file_path = file_details["storage_path"]
            if extension == ".pdf":
                extracted = self.document_service.extract_pdf(file_path)
            else:
                extracted = self.document_service.extract_docx(file_path)

            # 5. Generate chunks using the PostgreSQL document UUID
            chunks = self.chunking_service.create_chunks(
                document=extracted,
                document_id=document_id,
            )

            # 6. Index chunks in ChromaDB and mark document READY
            stored_count = self.vector_store.add_chunks(chunks)

            # 7. Refresh BM25 index
            self.hybrid_retrieval_service.refresh_index()

            self.repository.update_processing_details(
                document=document,
                total_pages=extracted.total_pages,
                total_chunks=stored_count,
            )

            return {
                "message": "Document processed successfully",
                "document_id": document_id,
                "filename": document.filename,
                "status": document.status,
                "total_pages": extracted.total_pages,
                "total_chunks": len(chunks),
                "stored_chunks": stored_count,
            }

        except Exception:
            if document is not None:
                try:
                    self.vector_store.delete_document_vectors(str(document.id))
                    self.hybrid_retrieval_service.refresh_index()
                except Exception as cleanup_error:
                    log_exception(
                        logger,
                        "Cleanup failed for document_id=%s",
                        cleanup_error,
                        document.id,
                    )

                self.repository.update_status(document, "FAILED")
            raise

    def get_document(self, document_id: uuid.UUID):

        return self.repository.get_by_id(document_id)

    def get_documents(
        self,
        page: int = 1,
        limit: int = 10,
        status: str | None = None
    ):

        return self.repository.get_all(
            page=page,
            limit=limit,
            status=status
        )

    def delete_document(self, document_id: uuid.UUID):

        document = self.repository.get_by_id(document_id)

        if not document:
            raise ValueError("Document not found")

        # Step 1: Mark document as deleting
        self.repository.update_status(
            document,
            status="DELETING"
        )

        # Step 2: Delete associated vectors from ChromaDB
        self.vector_store.delete_document_vectors(
            str(document.id)
        )

        # Step 3: Refresh BM25 index
        self.hybrid_retrieval_service.refresh_index()

        # Step 4: Delete original uploaded file
        self.file_storage.delete_file(
            document.storage_filename
        )

        # Step 5: Delete PostgreSQL record
        self.repository.delete(document)

        return {
            "message": "Document deleted successfully",
            "document_id": str(document.id)
        }
