from app.db.database import engine, Base

from app.models.conversation import Conversation
from app.models.document import Document
from app.models.message import Message


def init_db():
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    init_db()
