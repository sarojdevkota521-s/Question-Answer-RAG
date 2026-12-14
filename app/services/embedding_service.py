"""CPU-compatible multilingual embedding service."""

from app.config import Settings


class EmbeddingService:
    """Generates dense vector embeddings for English and Hebrew texts on CPU."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name: str = settings.EMBEDDING_MODEL
        self.device: str = settings.EMBEDDING_DEVICE
        self.dimension: int = settings.EMBEDDING_DIMENSION

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of document chunks into embedding vectors."""
        raise NotImplementedError("Text embedding pipeline is not implemented yet.")

    def embed_query(self, query: str) -> list[float]:
        """Encode a single customer query into an embedding vector."""
        raise NotImplementedError("Query embedding pipeline is not implemented yet.")

