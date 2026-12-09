
from langchain_core.documents import Document


def reciprocal_rank_fusion(
    result_lists: list[list[tuple[Document, float]]],
    k: int = 60,
) -> list[tuple[Document, float]]:
    """Combine multiple ranked retrieval lists using RRF."""

    fused_scores = {}
    documents = {}

    for results in result_lists:
        for rank, (doc, _) in enumerate(results, start=1):
            doc_id = (
                doc.metadata.get("source", ""),
                doc.metadata.get("parent_id", ""),
                doc.page_content,
            )

            fused_scores[doc_id] = (
                fused_scores.get(doc_id, 0.0)
                + 1.0 / (k + rank)
            )

            documents[doc_id] = doc

    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        (documents[doc_id], score)
        for doc_id, score in ranked_results
    ]
