
from pydantic import BaseModel, Field


class RAGAnswer(BaseModel):

    answer: str = Field(
        description="Answer based only on the provided document context"
    )

    citations: list[str] = Field(
        description="Source identifiers that support the answer, such as S1 and S2"
    )
