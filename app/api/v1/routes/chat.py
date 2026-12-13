
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.db.database import get_db

from app.schemas.chat import ChatRequest, ChatResponse

from app.services.conversation_service import (
    ConversationService
)


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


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
        raise HTTPException(
            status_code=500,
            detail="Failed to process conversation"
        )

    except ValueError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except Exception as exception:
        raise HTTPException(
            status_code=500,
            detail="Failed to process conversation"
        )
