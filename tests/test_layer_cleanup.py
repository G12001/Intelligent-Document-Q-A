import uuid
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.services.conversation_service import ConversationService
from app.services.document_management_service import DocumentManagementService
from app.services.document_service import DocumentService


class LayerCleanupTests(unittest.TestCase):

    def test_document_service_uses_basename_on_windows_paths(self):
        service = DocumentService()

        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Page 1"
        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]

        with patch(
            "app.services.document_service.PdfReader",
            return_value=mock_reader,
        ):
            extracted_pdf = service.extract_pdf(
                r"C:\uploads\sample-report.pdf"
            )

        self.assertEqual(extracted_pdf.filename, "sample-report.pdf")

        mock_para = MagicMock()
        mock_para.text = "Hello docx"
        mock_doc = MagicMock()
        mock_doc.paragraphs = [mock_para]

        with patch(
            "app.services.document_service.Document",
            return_value=mock_doc,
        ):
            extracted_docx = service.extract_docx(
                r"C:\uploads\notes.docx"
            )

        self.assertEqual(extracted_docx.filename, "notes.docx")

    def test_conversation_service_does_not_init_rag_for_crud(self):
        mock_db = MagicMock()
        with patch("app.services.conversation_service.RAGService") as mock_rag:
            service = ConversationService(mock_db)
            service.repository = MagicMock()
            service.repository.get_conversation.return_value = None

            self.assertFalse(
                service.delete_conversation(uuid.uuid4())
            )
            self.assertIsNone(
                service.get_conversation_history(uuid.uuid4())
            )
            mock_rag.assert_not_called()

    def test_document_management_upload_orchestrates_pipeline(self):
        async def run():
            mock_db = MagicMock()
            mock_vs = MagicMock()
            mock_vs.add_chunks.return_value = 1
            mock_hybrid = MagicMock()

            service = DocumentManagementService(
                db=mock_db,
                vector_store=mock_vs,
                hybrid_retrieval_service=mock_hybrid,
            )
            service.file_storage = MagicMock()
            service.file_storage.save_file = AsyncMock(
                return_value={
                    "storage_filename": "abc.pdf",
                    "storage_path": r"C:\tmp\abc.pdf",
                    "file_size": 128,
                }
            )
            service.repository = MagicMock()
            fake_doc = MagicMock()
            fake_doc.id = uuid.uuid4()
            fake_doc.filename = "report.pdf"
            fake_doc.status = "READY"
            service.repository.create.return_value = fake_doc

            mock_extracted = MagicMock()
            mock_extracted.total_pages = 1
            service.document_service = MagicMock()
            service.document_service.extract_pdf.return_value = mock_extracted
            service.chunking_service = MagicMock()
            service.chunking_service.create_chunks.return_value = [
                {"content": "chunk"}
            ]

            upload_file = MagicMock()
            upload_file.filename = "report.pdf"

            result = await service.upload_document(upload_file)

            self.assertEqual(result["stored_chunks"], 1)
            mock_vs.add_chunks.assert_called_once()
            mock_hybrid.refresh_index.assert_called_once()

        import asyncio
        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
