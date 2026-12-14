from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.logging import configure_logging, get_logger, log_exception

from app.api.v1.routes.document import router as document_router
from app.api.v1.routes.search import router as search_router
from app.api.v1.routes.chat import router as chat_router
from app.api.v1.routes.conversation import router as conversation_router
from app.api.v1.routes.document_management import router as document_management_router
configure_logging()
logger = get_logger(__name__)

app = FastAPI(
    title="Intelligent Document Q&A",
    description="RAG-powered document question answering system",
    version="1.0.0"
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    log_exception(
        logger,
        "Unhandled error on %s %s",
        exc,
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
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
