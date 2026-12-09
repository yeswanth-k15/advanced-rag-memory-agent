
from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.retrieval.hybrid_search import HybridRetriever


def test_hybrid_retriever_combines_dense_and_sparse_results():
    parent_a = Document(
        page_content="Python programming concepts",
        metadata={"source": "test.pdf", "parent_id": "1"},
    )

    parent_b = Document(
        page_content="Machine learning concepts",
        metadata={"source": "test.pdf", "parent_id": "2"},
    )

    parent_retriever = MagicMock()
    parent_retriever.invoke.return_value = [
        parent_a,
        parent_b,
    ]

    sparse_retriever = MagicMock()
    sparse_retriever.search.return_value = [
        (
            Document(
                page_content="Python programming",
                metadata={"source": "test.pdf", "parent_id": "1"},
            ),
            5.0,
        )
    ]

    retriever = HybridRetriever(
        parent_retriever=parent_retriever,
        sparse_retriever=sparse_retriever,
        parents=[parent_a, parent_b],
    )

    results = retriever.search(
        query="Python programming",
        k=20,
    )

    assert len(results) == 2
    assert results[0][0].page_content == "Python programming concepts"
    assert all(score > 0 for _, score in results)


def test_hybrid_retriever_handles_no_results():
    parent_retriever = MagicMock()
    parent_retriever.invoke.return_value = []

    sparse_retriever = MagicMock()
    sparse_retriever.search.return_value = []

    retriever = HybridRetriever(
        parent_retriever=parent_retriever,
        sparse_retriever=sparse_retriever,
        parents=[],
    )

    results = retriever.search(
        query="unknown query",
        k=20,
    )

    assert results == []
