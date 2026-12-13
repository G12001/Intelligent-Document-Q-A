import os
from threading import RLock

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.services.embedding_service import EmbeddingService

from dotenv import load_dotenv
load_dotenv()


class VectorStoreService:

    def __init__(self, embedding_service: EmbeddingService | None = None):
        self._embedding_service = embedding_service
        self._vector_store = None
        self._lock = RLock()

    @property
    def embedding_service(self) -> EmbeddingService:
        """Lazily initialize the embedding service on first use."""
        if self._embedding_service is None:
            with self._lock:
                if self._embedding_service is None:
                    self._embedding_service = EmbeddingService()
        return self._embedding_service

    @property
    def vector_store(self) -> Chroma:
        """Lazily open the Chroma vector store on first use."""
        if self._vector_store is None:
            with self._lock:
                if self._vector_store is None:
                    persist_directory = os.getenv(
                        "CHROMA_PERSIST_DIRECTORY",
                        "./storage/chroma"
                    )

                    os.makedirs(persist_directory, exist_ok=True)

                    self._vector_store = Chroma(
                        collection_name="document_chunks",
                        embedding_function=self.embedding_service.embeddings,
                        persist_directory=persist_directory
                    )
        return self._vector_store

    def add_chunks(self, chunks: list[dict]):

        documents = []
        ids = []

        for chunk in chunks:

            documents.append(
                Document(
                    page_content=chunk["content"],
                    metadata={
                        "document_id": str(chunk["document_id"]),
                        "filename": chunk["filename"],
                        "file_type": chunk["file_type"],
                        "page_number": chunk["page_number"],
                        "chunk_index": chunk["chunk_index"],
                        "chunk_id": (
                            f'{chunk["document_id"]}_{chunk["chunk_index"]}'
                        )
                    }
                )
            )

            ids.append(
                f'{chunk["document_id"]}_{chunk["chunk_index"]}'
            )

        if documents:
            self.vector_store.add_documents(
                documents=documents,
                ids=ids
            )

        return len(documents)

    def search_chunks(
        self,
        query: str,
        k: int = 5,
        document_id: str | None = None
    ):
        search_filter = None

        if document_id:
            search_filter = {
                "document_id": document_id
            }

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=search_filter
        )

        retrieved_chunks = []

        for document, distance in results:

            retrieved_chunks.append({
                "content": document.page_content,
                "metadata": document.metadata,
                "distance": float(distance)
            })

        return retrieved_chunks

    def delete_document_vectors(self, document_id: str):

        self.vector_store.delete(
            where={
                "document_id": document_id
            }
        )

    def get_all_chunks(self, document_id: str | None = None):
        """
        Load indexed chunks from ChromaDB.
        Used to build or rebuild the BM25 index.
        """

        search_filter = None

        if document_id:
            search_filter = {
                "document_id": str(document_id)
            }

        result = self.vector_store.get(
            where=search_filter,
            include=["documents", "metadatas"]
        )

        chunks = []

        for index, content in enumerate(result["documents"]):

            metadata = result["metadatas"][index]
            chunk_id = result["ids"][index]

            metadata["chunk_id"] = chunk_id

            chunks.append(
                Document(
                    page_content=content,
                    metadata=metadata
                )
            )

        return chunks

    def search_documents(
        self,
        query: str,
        k: int = 10,
        document_id: str | None = None
    ):
        """
        Return semantic results as LangChain Documents.
        """

        search_filter = None

        if document_id:
            search_filter = {
                "document_id": str(document_id)
            }

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=search_filter
        )

        chunks = []

        for document, distance in results:

            metadata = dict(document.metadata)

            metadata["chunk_id"] = (
                metadata.get("chunk_id")
                or f'{metadata["document_id"]}_{metadata["chunk_index"]}'
            )

            metadata["distance"] = float(distance)

            chunks.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata
                )
            )

        return chunks
