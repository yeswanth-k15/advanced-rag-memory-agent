
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from app.memory.memory_service import search_user_memories
from app.retrieval.hybrid_search import build_hybrid_retriever
from app.retrieval.compression_retriever import (
    create_contextual_compression_retriever,
)
from app.services.llm_service import generate_answer


DOCUMENT_PATH = Path("data/documents/sample.pdf")

# Experimentally selected threshold for this document.
COHERE_SCORE_THRESHOLD = 0.15


@lru_cache(maxsize=1)
def get_hybrid_retriever():
    """Build and cache the hybrid retriever."""
    return build_hybrid_retriever(str(DOCUMENT_PATH))


@lru_cache(maxsize=1)
def get_compression_retriever():
    """Build and cache the contextual compression retriever."""

    hybrid_retriever = get_hybrid_retriever()

    return create_contextual_compression_retriever(
        hybrid_retriever=hybrid_retriever,
        score_threshold=COHERE_SCORE_THRESHOLD,
    )


def process_chat(query: str, user_id: str) -> dict:
    total_start = perf_counter()

    # Retrieve the user's saved semantic memories.
    memory_result = search_user_memories(
        user_id=user_id,
        query=query,
    )

    user_memories = [
        item["memory"]
        for item in memory_result.get("results", [])
    ]

    if not DOCUMENT_PATH.exists():
        raise FileNotFoundError(
            f"Document not found: {DOCUMENT_PATH}"
        )

    # Perform hybrid child retrieval and Cohere compression.
    compression_retriever = get_compression_retriever()

    compressed_documents = compression_retriever.invoke(query)

    # Read actual retrieval and reranking timings.
    retrieval_latency_ms = (
        compression_retriever.base_retriever._last_latency_ms
    )

    rerank_latency_ms = (
        compression_retriever.base_compressor._last_latency_ms
    )

    document_context = "\n\n".join(
        document.page_content
        for document in compressed_documents
    )

    # Generate the final answer using Groq.
    generation_start = perf_counter()

    answer = generate_answer(
        query=query,
        user_memories=user_memories,
        document_context=document_context,
    )

    generation_latency_ms = (
        perf_counter() - generation_start
    ) * 1000

    total_latency_ms = (
        perf_counter() - total_start
    ) * 1000

    return {
        "answer": answer,
        "retrieval_latency_ms": round(
            retrieval_latency_ms, 2
        ),
        "rerank_latency_ms": round(
            rerank_latency_ms, 2
        ),
        "generation_latency_ms": round(
            generation_latency_ms, 2
        ),
        "total_latency_ms": round(
            total_latency_ms, 2
        ),
    }
