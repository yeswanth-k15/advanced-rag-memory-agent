
import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document


class SparseRetriever:
    """Keyword-based document retrieval using BM25."""

    def __init__(self, documents: list[Document]):
        self.documents = documents

        tokenized_documents = [
            self._tokenize(doc.page_content)
            for doc in documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Convert text into lowercase word tokens."""
        return re.findall(r"\b\w+\b", text.lower())

    def search(self, query: str, k: int = 5):
        """Retrieve documents using BM25 relevance scores."""

        if not query.strip() or not self.documents:
            return []

        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            if scores[index] <= 0:
                continue

            results.append(
                (self.documents[index], float(scores[index]))
            )

            if len(results) == k:
                break

        return results
