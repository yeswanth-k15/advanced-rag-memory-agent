import atexit
from pathlib import Path

from qdrant_client import QdrantClient, models
from langchain_qdrant import QdrantVectorStore

from app.core.config import settings
from app.services.embedding_service import embeddings
from app.ingestion.document_loader import load_pdf
from app.ingestion.chunker import create_parent_child_chunks


COLLECTION_NAME = "rag_documents_clean"
VECTOR_SIZE = 1024

QDRANT_PATH = Path(settings.QDRANT_PATH)
QDRANT_PATH.mkdir(parents=True, exist_ok=True)

qdrant_client = QdrantClient(path=str(QDRANT_PATH))
def close_qdrant_client():
    qdrant_client.close()


atexit.register(close_qdrant_client)

def create_vector_store() -> QdrantVectorStore:
    if not qdrant_client.collection_exists(COLLECTION_NAME):
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )


def index_pdf(file_path: str) -> int:
    text = load_pdf(file_path)

    _, child_documents = create_parent_child_chunks(
        text=text,
        source=file_path,
    )

    vector_store = create_vector_store()
    vector_store.add_documents(child_documents)

    return len(child_documents)


def semantic_search(query: str, k: int = 5):
    vector_store = create_vector_store()

    return vector_store.similarity_search_with_score(
        query=query,
        k=k,
    )
