from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.logging import get_logger, log_exception
from app.db.database import get_db

from app.schemas.chat import ChatRequest, ChatResponse

from app.services.conversation_service import (
    ConversationService
)


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)
logger = get_logger(__name__)


@router.post("/", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db)
):

    service = ConversationService(db)

    try:
        response = service.chat(
            conversation_id=request.conversation_id,
            question=request.question,
            k=request.k,
            document_id=request.document_id
        )

        return ChatResponse(**response)

    except ValidationError as exception:
        log_exception(
            logger,
            "Chat response validation failed for conversation_id=%s",
            exception,
            request.conversation_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to process conversation"
        )

    except ValueError as e:
        logger.warning(
            "Chat request failed for conversation_id=%s: %s",
            request.conversation_id,
            e,
        )
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except Exception as exception:
        log_exception(
            logger,
            "Failed to process chat for conversation_id=%s",
            exception,
            request.conversation_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to process conversation"
        )
