import uuid

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app.models.document import Document


class DocumentRepository:

    def __init__(self, db: Session):
        self.db = db

    def create(self, document: Document):

        self.db.add(document)
        self.db.commit()
        self.db.refresh(document)

        return document

    def get_by_id(self, document_id: uuid.UUID):

        return self.db.get(
            Document,
            document_id
        )

    def get_all(
        self,
        page: int = 1,
        limit: int = 10,
        status: str | None = None
    ):

        statement = select(Document)

        if status:
            statement = statement.where(
                Document.status == status
            )

        count_statement = (
            select(func.count())
            .select_from(statement.subquery())
        )

        total = self.db.scalar(count_statement)

        statement = (
            statement
            .order_by(Document.created_at.desc())
            .offset((page - 1) * limit)
            .limit(limit)
        )

        documents = self.db.scalars(statement).all()

        return {
            "items": documents,
            "total": total or 0,
            "page": page,
            "limit": limit
        }

    def update_status(
        self,
        document: Document,
        status: str
    ):

        document.status = status

        self.db.commit()
        self.db.refresh(document)

        return document

    def update_processing_details(
        self,
        document: Document,
        total_pages: int,
        total_chunks: int
    ):

        document.total_pages = total_pages
        document.total_chunks = total_chunks
        document.status = "READY"

        self.db.commit()
        self.db.refresh(document)

        return document

    def delete(self, document: Document):

        self.db.delete(document)
        self.db.commit()
