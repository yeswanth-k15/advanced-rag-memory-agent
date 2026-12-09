
from unittest.mock import patch

from langchain_core.documents import Document

from app.retrieval.cohere_reranker import compress_context


def test_compress_context_removes_low_score_documents():
    documents = [
        Document(page_content="Relevant document"),
        Document(page_content="Irrelevant document"),
        Document(page_content="Another relevant document"),
    ]

    mocked_results = [
        {"index": 0, "relevance_score": 0.85},
        {"index": 1, "relevance_score": 0.12},
        {"index": 2, "relevance_score": 0.65},
    ]

    with patch(
        "app.retrieval.cohere_reranker.rerank_with_scores",
        return_value=mocked_results,
    ):
        results = compress_context(
            query="test query",
            documents=documents,
            score_threshold=0.30,
        )

    assert len(results) == 2
    assert results[0].page_content == "Relevant document"
    assert results[1].page_content == "Another relevant document"

    assert results[0].metadata["relevance_score"] == 0.85
    assert results[1].metadata["relevance_score"] == 0.65


def test_compress_context_removes_all_low_score_documents():
    documents = [
        Document(page_content="Document A"),
        Document(page_content="Document B"),
    ]

    mocked_results = [
        {"index": 0, "relevance_score": 0.10},
        {"index": 1, "relevance_score": 0.20},
    ]

    with patch(
        "app.retrieval.cohere_reranker.rerank_with_scores",
        return_value=mocked_results,
    ):
        results = compress_context(
            query="test query",
            documents=documents,
            score_threshold=0.30,
        )

    assert results == []
