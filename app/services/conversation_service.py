import uuid

from sqlalchemy.orm import Session

from app.repositories.conversation_repository import (
    ConversationRepository
)

from app.services.rag_service import RAGService


class ConversationService:

    def __init__(
        self,
        db: Session,
        rag_service: RAGService | None = None,
    ):

        self.repository = ConversationRepository(db)
        self._rag_service = rag_service

    @property
    def rag_service(self) -> RAGService:
        """Lazily initialize RAGService only when chat generation is needed."""
        if self._rag_service is None:
            self._rag_service = RAGService()
        return self._rag_service

    def create_conversation(self):

        return self.repository.create_conversation()

    def get_all_conversations(
        self,
        page: int = 1,
        limit: int = 10,
    ):

        return self.repository.get_all_conversations(
            page=page,
            limit=limit,
        )

    def get_conversation_history(
        self,
        conversation_id: uuid.UUID,
        limit: int = 100,
    ):

        conversation = self.repository.get_conversation(conversation_id)

        if not conversation:
            return None

        return self.repository.get_messages(conversation_id, limit=limit)

    def delete_conversation(self, conversation_id: uuid.UUID) -> bool:

        conversation = self.repository.get_conversation(conversation_id)

        if not conversation:
            return False

        self.repository.delete_conversation(conversation)
        return True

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
