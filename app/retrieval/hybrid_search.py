
import hashlib
import json
import re
from pathlib import Path

from langchain_core.documents import Document

from app.ingestion.document_loader import load_pdf
from app.ingestion.chunker import create_parent_child_chunks
from app.retrieval.parent_retriever import create_parent_document_retriever
from app.retrieval.sparse_search import SparseRetriever
from app.retrieval.reranking import reciprocal_rank_fusion
from app.retrieval.cohere_reranker import rerank_documents


INDEX_MANIFEST_PATH = Path("data/index_manifest_clean.json")


def normalize_source(source: str) -> str:
    """Normalize a document path for consistent identification."""
    return Path(source).resolve().as_posix()


class HybridRetriever:
    """Combine dense parent retrieval, BM25, and RRF."""

    def __init__(
        self,
        parent_retriever,
        sparse_retriever,
        parents: list[Document],
    ):
        self.parent_retriever = parent_retriever
        self.sparse_retriever = sparse_retriever
        self.parents = parents

        self.parent_lookup = {
            (
                normalize_source(doc.metadata["source"]),
                doc.metadata["parent_id"],
            ): doc
            for doc in parents
        }

        self.parent_content_lookup = {
            (
                normalize_source(doc.metadata["source"]),
                doc.page_content,
            ): doc
            for doc in parents
        }

    def search(self, query: str, k: int = 20):
        """Combine dense and sparse results using RRF."""

        # 1. Dense parent retrieval.
        dense_documents = self.parent_retriever.invoke(query)

        dense_results = []
        seen_dense = set()

        for doc in dense_documents:
            source = normalize_source(
                doc.metadata.get("source", "")
            )
            key = (source, doc.page_content)

            if key in seen_dense:
                continue

            seen_dense.add(key)

            matching_parent = self.parent_content_lookup.get(key)

            if matching_parent is not None:
                dense_results.append((matching_parent, 1.0))

        # 2. Sparse child retrieval.
        sparse_children = self.sparse_retriever.search(
            query=query,
            k=k,
        )

        # Keep the maximum child score for each parent.
        sparse_parent_scores = {}

        for child_doc, score in sparse_children:
            key = (
                normalize_source(child_doc.metadata["source"]),
                child_doc.metadata["parent_id"],
            )

            if key in self.parent_lookup:
                current_score = sparse_parent_scores.get(
                    key,
                    float("-inf"),
                )

                sparse_parent_scores[key] = max(
                    current_score,
                    score,
                )

        sparse_parent_results = [
            (self.parent_lookup[key], score)
            for key, score in sparse_parent_scores.items()
        ]

        sparse_parent_results.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        # 3. Reciprocal Rank Fusion.
        fused_results = reciprocal_rank_fusion(
            [
                dense_results,
                sparse_parent_results,
            ]
        )

        return fused_results[:k]

    def search_child_candidates(
        self,
        query: str,
        k: int = 20,
    ) -> list[Document]:
        """
        Retrieve child chunks belonging to hybrid-ranked parents.

        Practice-question chunks are excluded for normal conceptual
        questions and retained for explicit practice requests.
        """

        # 1. Retrieve relevant parents using hybrid search.
        parent_results = self.search(
            query=query,
            k=k,
        )

        if not parent_results:
            return []

        selected_parent_keys = {
            (
                normalize_source(doc.metadata["source"]),
                doc.metadata["parent_id"],
            )
            for doc, score in parent_results
        }

        # 2. Detect explicit practice-question requests.
        include_practice_questions = bool(
            re.search(
                r"\b(practice questions?|quizzes?|quiz|test me|exercises?)\b",
                query,
                re.IGNORECASE,
            )
        )

        candidates = []
        seen = set()

        def add_child(child: Document):
            key = (
                normalize_source(child.metadata["source"]),
                child.metadata["parent_id"],
                child.page_content,
            )

            # Avoid duplicates and unrelated parent chunks.
            if key in seen or key[:2] not in selected_parent_keys:
                return

            # Exclude practice questions for conceptual queries.
            if (
                not include_practice_questions
                and child.metadata.get("section_type")
                == "practice_questions"
            ):
                return

            seen.add(key)
            candidates.append(child)

        # 3. Add BM25-ranked child chunks first.
        sparse_results = self.sparse_retriever.search(
            query=query,
            k=k,
        )

        for child, score in sparse_results:
            add_child(child)

        # 4. Add remaining children from selected parents.
        for child in self.sparse_retriever.documents:
            add_child(child)

        # 5. Return at most k unique candidates.
        return candidates[:k]


def build_hybrid_retriever(file_path: str) -> HybridRetriever:
    """Build a hybrid retriever with normalized document paths."""

    canonical_source = normalize_source(file_path)

    text = load_pdf(file_path)

    # Generate parent and child documents.
    parents, children = create_parent_child_chunks(
        text=text,
        source=canonical_source,
    )

    # Calculate the PDF hash.
    file_hash = hashlib.sha256(
        Path(file_path).read_bytes()
    ).hexdigest()

    INDEX_MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {}

    # Load and normalize the existing manifest.
    if INDEX_MANIFEST_PATH.exists():
        old_manifest = json.loads(
            INDEX_MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        for old_path, old_hash in old_manifest.items():
            normalized_path = normalize_source(old_path)

            if (
                normalized_path in manifest
                and manifest[normalized_path] != old_hash
            ):
                raise RuntimeError(
                    f"Conflicting hashes found for {normalized_path}"
                )

            manifest[normalized_path] = old_hash

    stored_hash = manifest.get(canonical_source)

    parent_retriever = create_parent_document_retriever()

    # Check whether the document needs indexing.
    if stored_hash == file_hash:

        print(
            f"Document already indexed: {canonical_source}"
        )

    elif stored_hash is not None:

        raise RuntimeError(
            "The PDF has changed since it was indexed. "
            "Reset the document index before re-indexing."
        )

    else:

        parent_retriever.add_documents([
            Document(
                page_content=text,
                metadata={
                    "source": canonical_source,
                },
            )
        ])

        manifest[canonical_source] = file_hash

        INDEX_MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=4),
            encoding="utf-8",
        )

        print(
            f"Document indexed successfully: {canonical_source}"
        )

    # Save the normalized manifest.
    INDEX_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    # Build sparse retriever using freshly generated child chunks.
    sparse_retriever = SparseRetriever(children)

    return HybridRetriever(
        parent_retriever=parent_retriever,
        sparse_retriever=sparse_retriever,
        parents=parents,
    )


def retrieve_relevant_documents(
    file_path: str,
    query: str,
    candidate_count: int = 20,
) -> list[Document]:
    """
    Retrieve child candidates, then rerank them using Cohere.
    """

    retriever = build_hybrid_retriever(file_path)

    candidate_documents = retriever.search_child_candidates(
        query=query,
        k=candidate_count,
    )

    return rerank_documents(
        query=query,
        documents=candidate_documents,
    )
