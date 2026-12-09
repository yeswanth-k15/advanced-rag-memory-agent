
from langchain_core.documents import Document

from app.retrieval.reranking import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_combines_dense_and_sparse_results():
    doc_a = Document(
        page_content="Python programming",
        metadata={"source": "test.pdf", "parent_id": "1"},
    )

    doc_b = Document(
        page_content="Machine learning",
        metadata={"source": "test.pdf", "parent_id": "2"},
    )

    doc_c = Document(
        page_content="Database systems",
        metadata={"source": "test.pdf", "parent_id": "3"},
    )

    # Simulated dense search results.
    dense_results = [
        (doc_a, 0.95),
        (doc_b, 0.85),
    ]

    # Simulated sparse BM25 search results.
    sparse_results = [
        (doc_b, 8.5),
        (doc_c, 7.2),
    ]

    fused_results = reciprocal_rank_fusion(
        result_lists=[dense_results, sparse_results]
    )

    # All three unique documents should be present.
    assert len(fused_results) == 3

    # Document B appears in both lists and should rank first.
    assert fused_results[0][0].page_content == "Machine learning"

    # Every fused score should be positive.
    assert all(score > 0 for _, score in fused_results)


def test_reciprocal_rank_fusion_handles_empty_results():
    fused_results = reciprocal_rank_fusion(
        result_lists=[[], []]
    )

    assert fused_results == []
