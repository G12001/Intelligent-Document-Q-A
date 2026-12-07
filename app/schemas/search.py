from pydantic import BaseModel, Field


class SearchRequest(BaseModel):

    query: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = None


class SearchResult(BaseModel):

    content: str
    metadata: dict
    distance: float


class SearchResponse(BaseModel):

    query: str
    total_results: int
    results: list[SearchResult]
