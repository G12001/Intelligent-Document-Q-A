
import uuid

from sqlalchemy.orm import Session

from app.repositories.conversation_repository import (
    ConversationRepository
)

from app.services.rag_service import RAGService


class ConversationService:

    def __init__(self, db: Session):

        self.repository = ConversationRepository(db)
        self.rag_service = RAGService()

    def create_conversation(self):

        return self.repository.create_conversation()

    def chat(
        self,
        conversation_id: uuid.UUID,
        question: str,
        k: int = 5,
        document_id: str | None = None
    ):

        # Step 1: Validate conversation
        conversation = self.repository.get_conversation(
            conversation_id
        )

        if not conversation:
            raise ValueError("Conversation not found")

        # Step 2: Fetch previous messages
        previous_messages = self.repository.get_messages(
            conversation_id,
            limit=10
        )

        history = [
            {
                "role": message.role,
                "content": message.content
            }
            for message in previous_messages
        ]

        # Step 3: Save the user's question
        self.repository.add_message(
            conversation_id=conversation_id,
            role="user",
            content=question
        )

        # Step 4: Generate RAG response
        response = self.rag_service.ask_question(
            question=question,
            k=k,
            document_id=document_id,
            history=history
        )

        # Step 5: Save assistant response
        self.repository.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=response["answer"]
        )

        return response
