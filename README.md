# Intelligent Document Q&A

A FastAPI RAG application for uploading PDF and DOCX documents, storing document chunks in ChromaDB, searching semantically, and answering questions with source citations.

## Features

- Upload and process PDF or DOCX documents
- Extract text and split documents into overlapping chunks
- Generate normalized Hugging Face embeddings
- Persist chunk vectors in ChromaDB
- Search relevant chunks by document or across all documents
- Chat with documents through a Groq-hosted language model
- Preserve conversation history in PostgreSQL
- Manage document status and delete documents and their vectors
- Interactive API documentation with Swagger UI

## Tech Stack

- FastAPI and Uvicorn
- PostgreSQL and SQLAlchemy/Alembic
- ChromaDB and LangChain
- Hugging Face embeddings
- Groq via `langchain-groq`
- PyPDF and python-docx

## Project Structure

```text
app/
  api/v1/routes/       API route definitions
  core/                Application configuration and security helpers
  db/                  SQLAlchemy engine and database initialization
  models/              SQLAlchemy models
  repositories/        Database access repositories
  schemas/             Pydantic request and response models
  services/            Upload, chunking, embedding, RAG, and vector services
migrations/            Alembic migration files
storage/
  chroma/              Persistent ChromaDB data
  uploads/             Uploaded document files
```

## Prerequisites

- Python 3.10 or newer
- PostgreSQL
- A Groq API key
- Internet access for the first Hugging Face embedding-model download

## Setup

### 1. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current dependency list may not include every package used by the source. If an import is missing, install it explicitly, for example:

```powershell
pip install sqlalchemy alembic psycopg[binary] langchain-huggingface langchain-chroma langchain-core langchain-groq langchain-text-splitters pypdf python-docx
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```dotenv
DATABASE_URL=postgresql+psycopg://postgres:password@localhost:5432/document_qa
GROQ_API_KEY=your_groq_api_key
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
CHROMA_PERSIST_DIRECTORY=./storage/chroma
```

`EMBEDDING_MODEL` and `CHROMA_PERSIST_DIRECTORY` are optional. The values shown are the application defaults.

PostgreSQL connection URLs differ by driver. For example, with `psycopg2` use:

```dotenv
DATABASE_URL=postgresql+psycopg2://postgres:password@localhost:5432/document_qa
```

### 4. Initialize PostgreSQL

Create the target database, then apply migrations:

```powershell
alembic upgrade head
```

### 5. Start the server

```powershell
uvicorn app.main:app --reload
```

Open:

- API: http://127.0.0.1:8000
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

## API Endpoints

All endpoints are prefixed with `/api/v1`.

| Method   | Endpoint                          | Description                                               |
| -------- | --------------------------------- | --------------------------------------------------------- |
| `GET`    | `/`                               | Health check                                              |
| `POST`   | `/documents/upload`               | Upload and index a PDF or DOCX                            |
| `GET`    | `/documents/`                     | List documents with pagination and optional status filter |
| `GET`    | `/documents/{document_id}`        | Get document details                                      |
| `DELETE` | `/documents/{document_id}`        | Delete a document and its vector chunks                   |
| `POST`   | `/search/`                        | Search document chunks                                    |
| `POST`   | `/coversations/`                  | Create a conversation                                     |
| `GET`    | `/coversations/{conversation_id}` | Get conversation history                                  |
| `POST`   | `/chat/`                          | Ask a question within a conversation                      |

The conversation prefix is currently spelled `/coversations` in the route implementation.

## Usage Example

### Upload a document

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/documents/upload" -F "file=@C:\path\to\document.pdf"
```

The response includes a `document_id`. Use it to scope searches or chat responses.

### Search

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/search/" `
  -H "Content-Type: application/json" `
  -d '{"query":"What are the main conclusions?","k":5}'
```

### Create a conversation

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/coversations/"
```

Copy the returned `conversation_id`, then use it in a chat request:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/chat/" `
  -H "Content-Type: application/json" `
  -d '{"conversation_id":"YOUR_CONVERSATION_ID","question":"Summarize the document","k":5}'
```

## Data and Processing

- Supported upload formats: `.pdf` and `.docx`
- Chunk size: 1000 characters
- Chunk overlap: 200 characters
- Default search result count: 5
- Maximum search/chat result count: 20
- Uploaded files are stored under `storage/uploads`
- Vector data is persisted under `storage/chroma`
- Documents move through `UPLOADED`, `PROCESSING`, `READY`, or `FAILED` states

## Development

Run tests if test cases are present:

```powershell
pytest
```

Create a migration after changing SQLAlchemy models:

```powershell
alembic revision --autogenerate -m "describe the change"
alembic upgrade head
```

## Troubleshooting

- `DATABASE_URL is not configured`: add `DATABASE_URL` to `.env`.
- Groq authentication errors: verify `GROQ_API_KEY` and the selected model access.
- PostgreSQL connection errors: confirm the database exists and the URL driver, host, port, username, and password are correct.
- First request is slow: the embedding model may be downloading or initializing.
- PDF/DOCX processing errors: verify that the file is readable and not password-protected.
