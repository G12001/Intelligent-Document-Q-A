
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


class BM25RetrieverService:

    def __init__(self):

        self.retriever = None
        self.documents = []

    def build_index(self, chunks: list[Document]):

        self.documents = chunks

        if not chunks:
            self.retriever = None
            return

        self.retriever = BM25Retriever.from_documents(
            chunks,
            k=10
        )

    def search(
        self,
        query: str,
        k: int = 10,
        document_id: str | None = None
    ):

        if not self.documents:
            return []

        # Apply document filtering before retrieval.
        filtered_documents = self.documents

        if document_id:
            filtered_documents = [
                document
                for document in self.documents
                if str(
                    document.metadata.get("document_id")
                ) == str(document_id)
            ]

        if not filtered_documents:
            return []

        # Use the existing retriever for the full corpus.
        if document_id is None:
            retriever = self.retriever

        else:
            # BM25Retriever doesn't provide the same
            # metadata filter interface as ChromaDB.
            retriever = BM25Retriever.from_documents(
                filtered_documents,
                k=k
            )

        if retriever is None:
            return []

        retriever.k = k

        return retriever.invoke(query)
