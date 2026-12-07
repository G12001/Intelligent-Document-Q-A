import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()


class EmbeddingService:

    def __init__(self):

        model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def generate_embedding(self, text: str):
        return self.embeddings.embed_query(text)

    def generate_embeddings(self, texts: list[str]):
        return self.embeddings.embed_documents(texts)


# import os
# from langchain_openai import OpenAIEmbeddings

# from dotenv import load_dotenv
# load_dotenv()


# class EmbeddingService:

#     def __init__(self):

#         self.embeddings = OpenAIEmbeddings(
#             model=os.getenv(
#                 "OPENAI_EMBEDDING_MODEL",
#                 "text-embedding-3-small"
#             )
#         )

#     def generate_embedding(self, text: str):
#         return self.embeddings.embed_query(text)

#     def generate_embeddings(self, texts: list[str]):
#         return self.embeddings.embed_documents(texts)


# import os
# from dotenv import load_dotenv
# from langchain_google_genai import GoogleGenerativeAIEmbeddings

# load_dotenv()


# class EmbeddingService:
#     def __init__(self):
#         self.embeddings = GoogleGenerativeAIEmbeddings(
#             model=os.getenv("GEMINI_EMBEDDING_MODEL",
#                             "models/text-embedding-004")
#         )

#     def generate_embedding(self, text: str) -> list[float]:
#         return self.embeddings.embed_query(text)

#     def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
#         return self.embeddings.embed_documents(texts)
