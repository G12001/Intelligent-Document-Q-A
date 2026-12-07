from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.schemas.document import (
    ExtractedDocument,
    DocumentChunk
)


class ChunkingService:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len
        )

    def create_chunks(self, document: ExtractedDocument, document_id: str) -> list[DocumentChunk]:

        chunks = []
        chunk_index = 0

        for page in document.pages:

            page_chunks = self.splitter.split_text(page.content)

            for content in page_chunks:

                chunks.append({
                    "document_id": document_id,
                    "filename": document.filename,
                    "file_type": document.file_type,
                    "page_number": page.page_number,
                    "chunk_index": chunk_index,
                    "content": content
                })

                chunk_index += 1

        return chunks
