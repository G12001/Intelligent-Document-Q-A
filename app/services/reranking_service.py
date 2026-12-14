from threading import RLock

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


class RerankingService:

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.model_name = model_name
        self._model: CrossEncoder | None = None
        self._lock = RLock()

    @property
    def model(self) -> CrossEncoder:
        """Lazily load the CrossEncoder model on first rerank call."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 5,
    ) -> list[Document]:

        if not documents:
            return []

        pairs = [
            (query, document.page_content)
            for document in documents
        ]

        scores = self.model.predict(pairs)

        reranked_documents: list[Document] = []

        for document, score in zip(documents, scores):
            metadata = dict(document.metadata)
            metadata["rerank_score"] = float(score)

            reranked_documents.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )

        reranked_documents.sort(
            key=lambda item: item.metadata["rerank_score"],
            reverse=True,
        )

        return reranked_documents[:top_k]
