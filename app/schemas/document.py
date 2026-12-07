from pydantic import BaseModel
from typing import List


class DocumentPage(BaseModel):
    page_number: int
    content: str


class ExtractedDocument(BaseModel):
    filename: str
    file_type: str
    total_pages: int
    pages: List[DocumentPage]


class DocumentChunk(BaseModel):
    document_id: str
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    content: str
