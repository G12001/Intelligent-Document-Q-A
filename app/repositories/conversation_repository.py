
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.message import Message


class ConversationRepository:

    def __init__(self, db: Session):
        self.db = db

    def create_conversation(self, title: str = "New Conversation"):

        conversation = Conversation(title=title)

        self.db.add(conversation)
        self.db.commit()
        self.db.refresh(conversation)

        return conversation

    def get_conversation(self, conversation_id: uuid.UUID):

        return self.db.get(
            Conversation,
            conversation_id
        )

    def add_message(
        self,
        conversation_id: uuid.UUID,
        role: str,
        content: str
    ):

        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content
        )

        self.db.add(message)

        self.db.commit()
        self.db.refresh(message)

        return message

    def get_messages(
        self,
        conversation_id: uuid.UUID,
        limit: int = 10
    ):

        statement = (
            select(Message)
            .where(
                Message.conversation_id == conversation_id
            )
            .order_by(Message.created_at.desc())
            .limit(limit)
        )

        messages = self.db.scalars(statement).all()

        return list(reversed(messages))
