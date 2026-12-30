
from time import perf_counter
from typing import Any

from pydantic import ConfigDict, Field, PrivateAttr

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever

from app.retrieval.cohere_reranker import reranker


class HybridSearchBaseRetriever(BaseRetriever):
    """Adapt hybrid child-level retrieval to LangChain."""

    hybrid_retriever: Any = Field(exclude=True)

    _last_latency_ms: float = PrivateAttr(default=0.0)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager):
        start = perf_counter()

        # Retrieve child chunks using hybrid-ranked parents.
        results = self.hybrid_retriever.search_child_candidates(
            query=query,
            k=20,
        )

        self._last_latency_ms = (
            perf_counter() - start
        ) * 1000

        return results


class CohereThresholdCompressor(BaseDocumentCompressor):
    """Rerank child documents and filter by relevance score."""

    cohere_reranker: Any = Field(exclude=True)

    score_threshold: float = 0.30
    top_n: int = 5

    _last_latency_ms: float = PrivateAttr(default=0.0)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def compress_documents(
        self,
        documents: list[Document],
        query: str,
        callbacks=None,
    ) -> list[Document]:

        if not documents:
            self._last_latency_ms = 0.0
            return []

        start = perf_counter()

        results = self.cohere_reranker.rerank(
            query=query,
            documents=documents,
            rank_fields=["page_content"],
        )

        compressed_documents = []

        for result in results:
            index = result["index"]
            score = result["relevance_score"]

            if score >= self.score_threshold:
                document = documents[index]

                document.metadata["relevance_score"] = score

                compressed_documents.append(document)

        self._last_latency_ms = (
            perf_counter() - start
        ) * 1000

        return compressed_documents[:self.top_n]


def create_contextual_compression_retriever(
    hybrid_retriever,
    score_threshold: float = 0.15,
) -> ContextualCompressionRetriever:
    """Create a child-level compression retriever using Cohere."""

    base_retriever = HybridSearchBaseRetriever(
        hybrid_retriever=hybrid_retriever,
    )

    compressor = CohereThresholdCompressor(
        cohere_reranker=reranker,
        score_threshold=score_threshold,
        top_n=5,
    )

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )
