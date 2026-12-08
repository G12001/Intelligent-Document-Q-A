import uuid

from datetime import datetime, timezone

from sqlalchemy import (
    Text,
    String,
    Integer,
    DateTime,
    BigInteger
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


class Document(Base):

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4
    )

    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False
    )

    storage_filename: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        nullable=False
    )

    storage_path: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    file_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    file_size: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(20),
        default="UPLOADED",
        index=True,
        nullable=False
    )

    total_pages: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    total_chunks: Mapped[int] = mapped_column(
        Integer,
        default=0
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc)
    )
