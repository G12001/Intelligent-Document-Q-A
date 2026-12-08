
from uuid import UUID
from datetime import datetime

from pydantic import BaseModel


class DocumentResponse(BaseModel):

    id: UUID
    filename: str
    file_type: str
    file_size: int
    status: str
    total_pages: int
    total_chunks: int
    created_at: datetime

    model_config = {
        "from_attributes": True
    }


class DocumentListResponse(BaseModel):

    items: list[DocumentResponse]
    total: int
    page: int
    limit: int


class DocumentDeleteResponse(BaseModel):

    message: str
    document_id: str
