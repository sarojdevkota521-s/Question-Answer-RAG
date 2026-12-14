"""Bilingual retrieval service coordinating query embedding and vector search."""

from app.config import Settings
from app.schemas import RetrievedChunk
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


class RetrievalService:
    """Retrieves relevant English and Hebrew chunks for a customer question."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        self.settings = settings
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k: int = settings.TOP_K

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Embed the user query and fetch the most relevant document chunks."""
        raise NotImplementedError("Retrieval pipeline is not implemented yet.")

