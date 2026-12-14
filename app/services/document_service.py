from pathlib import Path

from pypdf import PdfReader
from docx import Document
from app.schemas.document import (
    DocumentPage,
    ExtractedDocument
)


class DocumentService:
    def extract_pdf(self, file_path: str) -> ExtractedDocument:

        reader = PdfReader(file_path)

        pages = []

        for index, page in enumerate(reader.pages):

            content = page.extract_text() or ""

            pages.append(
                DocumentPage(
                    page_number=index + 1,
                    content=content
                )
            )

        return ExtractedDocument(
            filename=Path(file_path).name,
            file_type="pdf",
            total_pages=len(reader.pages),
            pages=pages
        )

    def extract_docx(self, file_path: str) -> ExtractedDocument:

        document = Document(file_path)

        content = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )

        pages = [
            DocumentPage(
                page_number=1,
                content=content
            )
        ]

        return ExtractedDocument(
            filename=Path(file_path).name,
            file_type="docx",
            total_pages=1,
            pages=pages
        )
