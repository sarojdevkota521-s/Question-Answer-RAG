"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized settings for the Tavor Trail Gear RAG backend."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Tavor Trail Gear RAG API"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False

    # Paths
    DOCUMENTS_DIR: Path = Path("documents")
    STORAGE_DIR: Path = Path("storage")
    CHROMA_PERSIST_DIR: Path = Path("storage/chroma")

    # Embeddings & Vector Store (CPU-compatible, free/open models)
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-small"
    EMBEDDING_DIMENSION: int = 384
    EMBEDDING_DEVICE: str = "cpu"
    COLLECTION_NAME: str = "documents"

    # Chunking & Retrieval
    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP: int = 30
    TOP_K: int = 5

    # External / Optional Services (no hardcoded secrets)
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: SecretStr | None = None
    DATABASE_URL: str = "sqlite:///./QA_backend.db"
    REDIS_URL: str | None = None
    CHAT_MEMORY_TTL: int = 86400

    # LLM Provider Keys (optional, supplied via .env)
    GOOGLE_API_KEY: SecretStr | None = None
    GROQ_API_KEY: SecretStr | None = None
    OPENAI_API_KEY: SecretStr | None = None
    LLM_PROVIDER: str = "gemini"
    LLM_MODEL: str = "gemini-3.5-flash-lite"

    @property
    def resolved_documents_dir(self) -> Path:
        """Return an absolute path to the Markdown documents directory."""
        if self.DOCUMENTS_DIR.is_absolute():
            return self.DOCUMENTS_DIR
        return BASE_DIR / self.DOCUMENTS_DIR

    @property
    def resolved_storage_dir(self) -> Path:
        """Return an absolute path to the local storage directory."""
        if self.STORAGE_DIR.is_absolute():
            return self.STORAGE_DIR
        return BASE_DIR / self.STORAGE_DIR

    @property
    def resolved_chroma_dir(self) -> Path:
        """Return an absolute path to the persistent ChromaDB directory."""
        if self.CHROMA_PERSIST_DIR.is_absolute():
            return self.CHROMA_PERSIST_DIR
        return BASE_DIR / self.CHROMA_PERSIST_DIR


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

