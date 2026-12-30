
import logging

from fastapi import APIRouter, HTTPException

from app.api.schemas import ChatRequest, ChatResponse
from app.memory.memory_service import (
    save_memory,
    get_user_memories,
)
from app.services.chat_service import process_chat


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["RAG Agent"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Process a user question using RAG and semantic memory."""

    try:
        result = process_chat(
            query=request.query,
            user_id=request.user_id,
        )

    except Exception:
        logger.exception("Chat processing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the chat request.",
        )

    # Memory saving is separate so a memory failure
    # does not discard an already generated answer.
    try:
        save_memory(
            user_id=request.user_id,
            message=request.query,
        )

    except Exception:
        logger.exception("Failed to save user memory")

    return ChatResponse(
        answer=result["answer"],
        user_id=request.user_id,
        session_id=request.session_id,
        retrieval_latency_ms=result["retrieval_latency_ms"],
        rerank_latency_ms=result["rerank_latency_ms"],
        generation_latency_ms=result["generation_latency_ms"],
        total_latency_ms=result["total_latency_ms"],
    )


@router.get("/users/{user_id}/memories")
def user_memories(user_id: str):
    """Return stored memories for a user."""

    if not user_id.strip():
        raise HTTPException(
            status_code=422,
            detail="User ID cannot be empty.",
        )

    try:
        return get_user_memories(user_id.strip())

    except Exception:
        logger.exception("Failed to retrieve user memories")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve user memories.",
        )
