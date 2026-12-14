import unittest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.reranking_service import RerankingService


class RerankingServiceTests(unittest.TestCase):

    def test_rerank_defers_model_load_and_handles_empty_documents(self):
        with patch("app.services.reranking_service.CrossEncoder") as mock_ce:
            service = RerankingService()
            mock_ce.assert_not_called()

            self.assertEqual(service.rerank("query", [], top_k=5), [])
            mock_ce.assert_not_called()

    def test_rerank_scores_sorts_descending_and_respects_top_k(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.2, 0.95, 0.6]

        docs = [
            Document(page_content="low", metadata={"chunk_id": "d_0"}),
            Document(page_content="high", metadata={"chunk_id": "d_1"}),
            Document(page_content="mid", metadata={"chunk_id": "d_2"}),
        ]

        with patch(
            "app.services.reranking_service.CrossEncoder",
            return_value=mock_model,
        ) as mock_ce:
            service = RerankingService()
            reranked = service.rerank("test query", docs, top_k=2)

            mock_ce.assert_called_once_with(
                "cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            mock_model.predict.assert_called_once_with([
                ("test query", "low"),
                ("test query", "high"),
                ("test query", "mid"),
            ])

        self.assertEqual(len(reranked), 2)
        self.assertEqual(
            [doc.metadata["chunk_id"] for doc in reranked],
            ["d_1", "d_2"],
        )
        self.assertEqual(reranked[0].metadata["rerank_score"], 0.95)
        self.assertEqual(reranked[1].metadata["rerank_score"], 0.6)
        self.assertNotIn("rerank_score", docs[0].metadata)

    def test_hybrid_search_returns_rerank_score_from_document_metadata(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = [0.4, 0.85]

        docs = [
            Document(
                page_content="chunk one",
                metadata={
                    "chunk_id": "doc1_0",
                    "document_id": "doc1",
                    "filename": "a.pdf",
                    "file_type": "pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                    "distance": 0.1,
                },
            ),
            Document(
                page_content="chunk two",
                metadata={
                    "chunk_id": "doc1_1",
                    "document_id": "doc1",
                    "filename": "a.pdf",
                    "file_type": "pdf",
                    "page_number": 1,
                    "chunk_index": 1,
                    "distance": 0.3,
                },
            ),
        ]

        mock_vector_store = MagicMock()
        mock_vector_store.get_all_chunks.return_value = docs
        mock_vector_store.search_documents.return_value = docs

        with patch(
            "app.services.reranking_service.CrossEncoder",
            return_value=mock_model,
        ):
            hybrid = HybridRetrievalService(
                vector_store_service=mock_vector_store,
                rerank_service=RerankingService(),
            )
            results = hybrid.search("chunk two", final_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["metadata"]["chunk_id"], "doc1_1")
        self.assertEqual(results[0]["rerank_score"], 0.85)
        self.assertEqual(results[1]["rerank_score"], 0.4)


if __name__ == "__main__":
    unittest.main()
