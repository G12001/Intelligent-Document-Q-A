from fastapi import FastAPI

from app.api.v1.routes.document import router as document_router
from app.api.v1.routes.search import router as search_router
from app.api.v1.routes.chat import router as chat_router
from app.api.v1.routes.conversation import router as conversation_router
from app.api.v1.routes.document_management import router as document_management_router
app = FastAPI(
    title="Intelligent Document Q&A",
    description="RAG-powered document question answering system",
    version="1.0.0"
)


@app.get("/", tags=["Health"])
def health_check():
    return {
        "message": "Intelligent Document Q&A API is running"
    }


app.include_router(
    document_router,
    prefix="/api/v1"
)
app.include_router(
    search_router,
    prefix="/api/v1"
)
app.include_router(
    chat_router,
    prefix="/api/v1"
)
app.include_router(
    conversation_router,
    prefix="/api/v1"
)

app.include_router(
    document_management_router,
    prefix="/api/v1"
)
