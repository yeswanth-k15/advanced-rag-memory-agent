
from langchain_cohere import CohereRerank
from langchain_core.documents import Document

from app.core.config import settings


reranker = CohereRerank(
    model=settings.COHERE_RERANK_MODEL,
    top_n=5,
    cohere_api_key=settings.COHERE_API_KEY,
)


def rerank_with_scores(
    query: str,
    documents: list[Document],
) -> list[dict]:
    """Return Cohere ranking results with relevance scores."""

    if not documents:
        return []

    return reranker.rerank(
        query=query,
        documents=documents,
        rank_fields=["page_content"],
    )


def compress_context(
    query: str,
    documents: list[Document],
    score_threshold: float = 0.30,
) -> list[Document]:
    """Filter irrelevant documents and keep at most five."""

    if not documents:
        return []

    ranking_results = rerank_with_scores(query, documents)

    compressed_documents = []

    for result in ranking_results:
        index = result["index"]
        score = result["relevance_score"]

        if score >= score_threshold:
            doc = documents[index]

            doc.metadata["relevance_score"] = score
            compressed_documents.append(doc)

    return compressed_documents[:5]


def rerank_documents(
    query: str,
    documents: list[Document],
) -> list[Document]:
    """Rerank documents and apply context compression."""

    return compress_context(
        query=query,
        documents=documents,
        score_threshold=0.30,
    )
