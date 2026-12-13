import unittest

from langchain_core.documents import Document

from app.schemas.chat import ChatResponse
from app.services.retrieval_fusion_service import RetrievalFusionService


class HybridRetrievalValidationTests(unittest.TestCase):

    def setUp(self):
        self.fusion_service = RetrievalFusionService()

    def test_rrf_preserves_semantic_metadata_when_bm25_follows(self):
        semantic_doc = Document(
            page_content="Vector search chunk",
            metadata={
                "chunk_id": "doc1_0",
                "filename": "report.pdf",
                "file_type": "pdf",
                "page_number": 1,
                "chunk_index": 0,
                "distance": 0.25,
            },
        )
        bm25_doc = Document(
            page_content="Vector search chunk",
            metadata={"chunk_id": "doc1_0"},
        )

        fused = self.fusion_service.reciprocal_rank_fusion(
            result_lists=[[semantic_doc], [bm25_doc]],
            k=60,
            top_n=5,
        )

        self.assertEqual(len(fused), 1)
        metadata = fused[0].metadata
        self.assertEqual(metadata["chunk_id"], "doc1_0")
        self.assertEqual(metadata["distance"], 0.25)
        self.assertEqual(metadata["filename"], "report.pdf")
        self.assertIn("rrf_score", metadata)
        self.assertNotIn("rrf_score", semantic_doc.metadata)

    def test_rrf_merges_distance_when_bm25_precedes_semantic(self):
        bm25_doc = Document(
            page_content="Hybrid chunk",
            metadata={
                "chunk_id": "doc1_1",
                "filename": "report.pdf",
                "file_type": "pdf",
                "page_number": 2,
                "chunk_index": 1,
            },
        )
        semantic_doc = Document(
            page_content="Hybrid chunk",
            metadata={
                "chunk_id": "doc1_1",
                "filename": "report.pdf",
                "file_type": "pdf",
                "page_number": 2,
                "chunk_index": 1,
                "distance": 0.42,
            },
        )

        fused = self.fusion_service.reciprocal_rank_fusion(
            result_lists=[[bm25_doc], [semantic_doc]],
            k=60,
            top_n=5,
        )

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].metadata["distance"], 0.42)
        self.assertNotIn("distance", bm25_doc.metadata)

    def test_chat_response_allows_none_distance_for_bm25_only_source(self):
        response = ChatResponse(
            answer="The answer is in S1 and S2.",
            rewritten_question="What is the answer?",
            sources=[
                {
                    "source_id": "S1",
                    "filename": "report.pdf",
                    "file_type": "pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                    "content": "Semantic + BM25 hit",
                    "distance": 0.25,
                },
                {
                    "source_id": "S2",
                    "filename": "report.pdf",
                    "file_type": "pdf",
                    "page_number": 3,
                    "chunk_index": 2,
                    "content": "BM25-only hit",
                    "distance": None,
                },
            ],
        )

        self.assertEqual(response.sources[0].distance, 0.25)
        self.assertIsNone(response.sources[1].distance)


if __name__ == "__main__":
    unittest.main()
