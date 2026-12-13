
import uuid

from sqlalchemy.orm import Session

from app.repositories.document_repository import DocumentRepository
from app.services.file_storage_service import FileStorageService

from app.core.services import (
    get_hybrid_retrieval_service,
    get_vector_store_service,
)


class DocumentManagementService:

    def __init__(self, db: Session):

        self.repository = DocumentRepository(db)
        self.vector_store = get_vector_store_service()
        self.file_storage = FileStorageService()

        # Use the same BM25 index as RAGService and upload route.
        self.hybrid_retrieval_service = get_hybrid_retrieval_service()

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
