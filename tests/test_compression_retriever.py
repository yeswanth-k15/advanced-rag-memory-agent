
from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.retrieval.compression_retriever import (
    CohereThresholdCompressor,
    HybridSearchBaseRetriever,
)


def test_hybrid_base_retriever_returns_documents():
    document = Document(
        page_content="Python is a programming language."
    )

    hybrid = MagicMock()
    hybrid.search.return_value = [(document, 0.95)]

    retriever = HybridSearchBaseRetriever(
        hybrid_retriever=hybrid
    )

    results = retriever.invoke("What is Python?")

    assert len(results) == 1
    assert results[0].page_content == document.page_content
    assert retriever._last_latency_ms >= 0


def test_compressor_filters_low_score_documents():
    documents = [
        Document(page_content="Relevant document"),
        Document(page_content="Irrelevant document"),
    ]

    cohere_mock = MagicMock()
    cohere_mock.rerank.return_value = [
        {"index": 0, "relevance_score": 0.90},
        {"index": 1, "relevance_score": 0.10},
    ]

    compressor = CohereThresholdCompressor(
        cohere_reranker=cohere_mock,
        score_threshold=0.30,
        top_n=5,
    )

    results = compressor.compress_documents(
        documents=documents,
        query="Python",
    )

    assert len(results) == 1
    assert results[0].page_content == "Relevant document"
    assert results[0].metadata["relevance_score"] == 0.90
    assert compressor._last_latency_ms >= 0


def test_compressor_handles_empty_documents():
    cohere_mock = MagicMock()

    compressor = CohereThresholdCompressor(
        cohere_reranker=cohere_mock
    )

from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.retrieval.compression_retriever import (
    CohereThresholdCompressor,
    HybridSearchBaseRetriever,
)


def test_hybrid_base_retriever_returns_documents():
    document = Document(
        page_content="Python is a programming language."
    )

    hybrid = MagicMock()

    # Updated mock for child-level retrieval.
    hybrid.search_child_candidates.return_value = [document]

    retriever = HybridSearchBaseRetriever(
        hybrid_retriever=hybrid
    )

    results = retriever.invoke("What is Python?")

    assert len(results) == 1
    assert results[0].page_content == document.page_content
    assert retriever._last_latency_ms >= 0

    hybrid.search_child_candidates.assert_called_once_with(
        query="What is Python?",
        k=20,
    )


def test_compressor_filters_low_score_documents():
    documents = [
        Document(page_content="Relevant document"),
        Document(page_content="Irrelevant document"),
    ]

    cohere_mock = MagicMock()

    cohere_mock.rerank.return_value = [
        {"index": 0, "relevance_score": 0.90},
        {"index": 1, "relevance_score": 0.10},
    ]

    compressor = CohereThresholdCompressor(
        cohere_reranker=cohere_mock,
        score_threshold=0.30,
        top_n=5,
    )

    results = compressor.compress_documents(
        documents=documents,
        query="Python",
    )

    assert len(results) == 1
    assert results[0].page_content == "Relevant document"
    assert results[0].metadata["relevance_score"] == 0.90
    assert compressor._last_latency_ms >= 0


def test_compressor_handles_empty_documents():
    cohere_mock = MagicMock()

    compressor = CohereThresholdCompressor(
        cohere_reranker=cohere_mock
    )

    results = compressor.compress_documents(
        documents=[],
        query="Python",
    )

    assert results == []
    cohere_mock.rerank.assert_not_called()
    assert compressor._last_latency_ms == 0.0

    results = compressor.compress_documents(
        documents=[],
        query="Python",
    )

    assert results == []
    cohere_mock.rerank.assert_not_called()
    assert compressor._last_latency_ms == 0.0
