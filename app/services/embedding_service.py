import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()


class EmbeddingService:

    def __init__(self):
        model_name = (
            os.getenv("OPENAI_EMBEDDING_MODEL")
            or "text-embedding-3-small"
        )
        self.embeddings = OpenAIEmbeddings(model=model_name)

    def generate_embedding(self, text: str):
        return self.embeddings.embed_query(text)

    def generate_embeddings(self, texts: list[str]):
        return self.embeddings.embed_documents(texts)
