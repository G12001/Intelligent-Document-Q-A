from uuid import UUID
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    conversation_id: UUID
    question: str = Field(
        min_length=3,
        max_length=2000
    )
    document_id: str | None = None
    k: int = Field(
        default=5,
        ge=1,
        le=20
    )


class SourceReference(BaseModel):

    source_id: str
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    content: str
    distance: float | None = None


class ChatResponse(BaseModel):

    answer: str
    sources: list[SourceReference]
    rewritten_question: str
