import os

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.services.embedding_service import EmbeddingService

from dotenv import load_dotenv
load_dotenv()


class VectorStoreService:

    def __init__(self):
        self.embedding_service = EmbeddingService()

        persist_directory = os.getenv(
            "CHROMA_PERSIST_DIRECTORY",
            "./storage/chroma"
        )

        os.makedirs(persist_directory, exist_ok=True)

        self.vector_store = Chroma(
            collection_name="document_chunks",
            embedding_function=self.embedding_service.embeddings,
            persist_directory=persist_directory
        )

    def add_chunks(self, chunks: list[dict]):

        documents = []
        ids = []

        for chunk in chunks:

            documents.append(
                Document(
                    page_content=chunk["content"],
                    metadata={
                        "document_id": chunk["document_id"],
                        "filename": chunk["filename"],
                        "file_type": chunk["file_type"],
                        "page_number": chunk["page_number"],
                        "chunk_index": chunk["chunk_index"]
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
