import ast
import os
import pathlib
import sys
import unittest
from unittest.mock import patch

from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings

from app.services.embedding_service import EmbeddingService


ROOT = pathlib.Path(__file__).resolve().parent.parent

IMPORT_TO_PACKAGE = {
    "alembic": "alembic",
    "docx": "python-docx",
    "dotenv": "python-dotenv",
    "fastapi": "fastapi",
    "langchain_chroma": "langchain-chroma",
    "langchain_community": "langchain-community",
    "langchain_core": "langchain-core",
    "langchain_groq": "langchain-groq",
    "langchain_openai": "langchain-openai",
    "langchain_text_splitters": "langchain-text-splitters",
    "pydantic": "pydantic",
    "pypdf": "pypdf",
    "sentence_transformers": "sentence-transformers",
    "sqlalchemy": "sqlalchemy",
}


class EmbeddingAndDependenciesTests(unittest.TestCase):

    def test_embedding_service_uses_openai_default_model(self):
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key", "OPENAI_EMBEDDING_MODEL": ""},
            clear=False,
        ):
            service = EmbeddingService()

        self.assertIsInstance(service.embeddings, OpenAIEmbeddings)
        self.assertEqual(service.embeddings.model, "text-embedding-3-small")

    def test_embedding_service_respects_openai_embedding_model_env(self):
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_EMBEDDING_MODEL": "text-embedding-3-large",
            },
            clear=False,
        ):
            service = EmbeddingService()

        self.assertIsInstance(service.embeddings, OpenAIEmbeddings)
        self.assertEqual(service.embeddings.model, "text-embedding-3-large")

    def test_rag_service_keeps_groq_llm(self):
        rag_source = (ROOT / "app" / "services" / "rag_service.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("ChatGroq", rag_source)
        self.assertIsNotNone(ChatGroq)

    def test_requirements_covers_all_imports_and_excludes_huggingface(self):
        req_lines = [
            line.strip().lower()
            for line in (ROOT / "requirements.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        req_names = {
            line.split("==", 1)[0].split("[", 1)[0]
            for line in req_lines
        }

        for disallowed in (
            "langchain-huggingface",
            "huggingface-hub",
            "huggingface_hub",
        ):
            self.assertNotIn(disallowed, req_names)

        for required_runtime in (
            "chromadb",
            "psycopg",
            "rank-bm25",
            "sentence-transformers",
            "uvicorn",
            "python-multipart",
        ):
            self.assertIn(required_runtime, req_names)

        discovered_imports = set()
        for folder in ("app", "migrations"):
            for path in (ROOT / folder).rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            discovered_imports.add(alias.name.split(".")[0])
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        discovered_imports.add(node.module.split(".")[0])

        third_party = {
            name
            for name in discovered_imports
            if name not in sys.stdlib_module_names and name != "app"
        }

        for mod in third_party:
            self.assertIn(mod, IMPORT_TO_PACKAGE)
            self.assertIn(IMPORT_TO_PACKAGE[mod], req_names)


if __name__ == "__main__":
    unittest.main()
