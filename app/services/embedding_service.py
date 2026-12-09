
from langchain_cohere import CohereEmbeddings

from app.core.config import settings


embeddings = CohereEmbeddings(
    model=settings.COHERE_EMBEDDING_MODEL,
    cohere_api_key=settings.COHERE_API_KEY,
)


def embed_query(text: str) -> list[float]:
    """Convert a query into an embedding vector."""
    return embeddings.embed_query(text)


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Convert multiple documents into embedding vectors."""
    return embeddings.embed_documents(texts)
