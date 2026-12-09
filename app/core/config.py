
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Advanced RAG Agent"
    APP_VERSION: str = "1.0.0"

    COHERE_API_KEY: str
    GROQ_API_KEY: str

    QDRANT_PATH: str = "data/qdrant_documents"

    GROQ_MODEL: str = "openai/gpt-oss-120b"
    COHERE_EMBEDDING_MODEL: str = "embed-english-v3.0"
    COHERE_RERANK_MODEL: str = "rerank-english-v3.0"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
