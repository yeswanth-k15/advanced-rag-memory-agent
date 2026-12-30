
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10000)
    user_id: str = Field(..., min_length=1, max_length=128)
    session_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("query", "user_id", "session_id", mode="before")
    @classmethod
    def strip_and_validate(cls, value):
        if isinstance(value, str):
            value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty or whitespace.")

        return value


class ChatResponse(BaseModel):
    answer: str
    user_id: str
    session_id: str
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
