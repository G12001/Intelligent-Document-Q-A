import os
import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

import app.core.services as services_module
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.vector_store_service import VectorStoreService


class LazyStartupTests(unittest.TestCase):

    def test_vector_store_service_defers_embedding_and_chroma_until_used(self):
        with (
            patch("app.services.vector_store_service.EmbeddingService") as mock_emb,
            patch("app.services.vector_store_service.Chroma") as mock_chroma,
        ):
            service = VectorStoreService()
            mock_emb.assert_not_called()
            mock_chroma.assert_not_called()

            _ = service.vector_store
            mock_emb.assert_called_once()
            mock_chroma.assert_called_once()

    def test_hybrid_retrieval_service_defers_index_until_first_search(self):
        mock_vector_store = MagicMock()
        chunk = Document(
            page_content="FastAPI lazy startup test",
            metadata={
                "chunk_id": "doc1_0",
                "document_id": "doc1",
                "filename": "test.pdf",
                "file_type": "pdf",
                "page_number": 1,
                "chunk_index": 0,
                "distance": 0.1,
            },
        )
        mock_vector_store.get_all_chunks.return_value = [chunk]
        mock_vector_store.search_documents.return_value = [chunk]

        mock_rerank = MagicMock()
        mock_rerank.rerank.side_effect = (
            lambda query, documents, top_k=5: documents[:top_k]
        )

        hybrid = HybridRetrievalService(
            vector_store_service=mock_vector_store,
            rerank_service=mock_rerank,
        )
        mock_vector_store.get_all_chunks.assert_not_called()

        results = hybrid.search("lazy startup")
        self.assertEqual(len(results), 1)
        mock_vector_store.get_all_chunks.assert_called_once()

        hybrid.search("second query")
        mock_vector_store.get_all_chunks.assert_called_once()

        hybrid.refresh_index()
        self.assertEqual(mock_vector_store.get_all_chunks.call_count, 2)

    def test_core_services_getters_are_lazy_singletons(self):
        with (
            patch.object(services_module, "_vector_store_service", None),
            patch.object(services_module, "_hybrid_retrieval_service", None),
            patch("app.services.vector_store_service.EmbeddingService") as mock_emb,
            patch("app.services.vector_store_service.Chroma") as mock_chroma,
        ):
            vs1 = services_module.get_vector_store_service()
            vs2 = services_module.get_vector_store_service()
            hs1 = services_module.get_hybrid_retrieval_service()
            hs2 = services_module.get_hybrid_retrieval_service()

            self.assertIs(vs1, vs2)
            self.assertIs(hs1, hs2)
            self.assertIs(hs1.vector_store_service, vs1)
            mock_emb.assert_not_called()
            mock_chroma.assert_not_called()

    def test_import_app_main_without_openai_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            import app.main  # noqa: F401
            self.assertIsNotNone(app.main.app)


if __name__ == "__main__":
    unittest.main()
