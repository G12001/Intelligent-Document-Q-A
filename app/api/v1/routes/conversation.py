from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db

from app.services.conversation_service import ConversationService

from app.schemas.conversation import (
    ConversationMessageResponse,
    ConversationCreateResponse,
    ConversationHistoryResponse,
    ConversationGetAllResponse
)


router = APIRouter(
    prefix="/coversations",
    tags=["Conversations"]
)


@router.post("/", response_model=ConversationCreateResponse)
def create_conversation(db: Session = Depends(get_db)):

    service = ConversationService(db)

    conversation = service.create_conversation()

    return conversation


@router.get("/", response_model=ConversationGetAllResponse)
def get_all_conversations(
    page: int = 1,
    limit: int = 10,
    db: Session = Depends(get_db)
):

    service = ConversationService(db)

    return service.repository.get_all_conversations(
        page=page,
        limit=limit
    )


@router.get("/{conversation_id}", response_model=ConversationHistoryResponse)
def get_conversation_history(conversation_id: UUID, db: Session = Depends(get_db)):

    service = ConversationService(db)

    conversation = service.repository.get_conversation(conversation_id)

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    messages = service.repository.get_messages(conversation_id, limit=100)

    return ConversationHistoryResponse(
        conversation_id=conversation_id,
        messages=[
            ConversationMessageResponse.model_validate(message)
            for message in messages
        ]
    )

@router.delete("/{conversation_id}")
def delete_conversation(conversation_id: UUID, db: Session = Depends(get_db)):

    service = ConversationService(db)

    conversation = service.repository.get_conversation(conversation_id)

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    service.repository.delete_conversation(conversation)

    return {
        "message": "Conversation deleted successfully"
    }