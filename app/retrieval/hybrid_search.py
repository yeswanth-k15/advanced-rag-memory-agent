import hashlib
import json
from pathlib import Path
from langchain_core.documents import Document

from app.ingestion.document_loader import load_pdf
from app.ingestion.chunker import create_parent_child_chunks
from app.retrieval.parent_retriever import create_parent_document_retriever
from app.retrieval.sparse_search import SparseRetriever
from app.retrieval.reranking import reciprocal_rank_fusion
from app.retrieval.cohere_reranker import rerank_documents
INDEX_MANIFEST_PATH = Path("data/index_manifest.json")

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

        # Create a consistent lookup for parent documents.
        self.parent_lookup = {
            (
                doc.metadata["source"],
                doc.metadata["parent_id"],
            ): doc
            for doc in parents
        }

        self.parent_content_lookup = {
            (doc.metadata["source"], doc.page_content): doc
            for doc in parents
        }

    def search(self, query: str, k: int = 20):
        """Combine dense and sparse parent results using RRF."""

        # 1. Dense retrieval through ParentDocumentRetriever.
        dense_documents = self.parent_retriever.invoke(query)

        dense_results = []

        for doc in dense_documents:
            key = (doc.metadata.get("source"), doc.page_content)
            matching_parent = self.parent_content_lookup.get(key)

            if matching_parent is not None:
                dense_results.append((matching_parent, 1.0))

        # 2. Sparse retrieval through BM25.
        sparse_children = self.sparse_retriever.search(
            query=query,
            k=k,
        )

        # Map sparse child results to their parent documents.
        sparse_parent_scores = {}

        for child_doc, score in sparse_children:
            key = (
                child_doc.metadata["source"],
                child_doc.metadata["parent_id"],
            )

            if key in self.parent_lookup:
                sparse_parent_scores[key] = (
                    sparse_parent_scores.get(key, 0.0) + score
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


def build_hybrid_retriever(file_path: str) -> HybridRetriever:
    text = load_pdf(file_path)

    parents, children = create_parent_child_chunks(
        text=text,
        source=file_path,
    )

    # Calculate a hash to identify the current PDF version.
    file_hash = hashlib.sha256(
        Path(file_path).read_bytes()
    ).hexdigest()

    INDEX_MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {}

    if INDEX_MANIFEST_PATH.exists():
        manifest = json.loads(
            INDEX_MANIFEST_PATH.read_text(encoding="utf-8")
        )

    stored_hash = manifest.get(file_path)

    parent_retriever = create_parent_document_retriever()

    if stored_hash == file_hash:
        print(f"Document already indexed: {file_path}")

    elif stored_hash is not None:
        raise RuntimeError(
            "The PDF has changed since it was indexed. "
            "The existing Qdrant and parent-document data must "
            "be reset before re-indexing."
        )

    else:
        parent_retriever.add_documents([
            Document(
                page_content=text,
                metadata={"source": file_path},
            )
        ])

        manifest[file_path] = file_hash

        INDEX_MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=4),
            encoding="utf-8",
        )

        print(f"Document indexed successfully: {file_path}")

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
) -> list:
    """Retrieve, fuse, and rerank relevant parent documents."""

    retriever = build_hybrid_retriever(file_path)

    hybrid_results = retriever.search(
        query=query,
        k=candidate_count,
    )

    candidate_documents = [
        doc for doc, score in hybrid_results
    ]

    return rerank_documents(
        query=query,
        documents=candidate_documents,
    )
