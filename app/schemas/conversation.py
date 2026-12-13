from uuid import UUID
from datetime import datetime

from pydantic import BaseModel


class ConversationCreateResponse(BaseModel):

    id: UUID
    title: str
    created_at: datetime

    model_config = {
        "from_attributes": True
    }


class ConversationGetAllResponse(BaseModel):
    items: list[ConversationCreateResponse]
    total: int
    page: int
    limit: int


class ConversationMessageResponse(BaseModel):

    id: UUID
    role: str
    content: str
    created_at: datetime

    model_config = {
        "from_attributes": True
    }


class ConversationHistoryResponse(BaseModel):

    conversation_id: UUID
    messages: list[ConversationMessageResponse]
