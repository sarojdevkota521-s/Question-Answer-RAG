"""Vector store abstraction for local storage or Qdrant collections."""

from pathlib import Path

from app.config import Settings
from app.schemas import DocumentChunk, RetrievedChunk


class VectorStore:
    """Manages persistence and similarity search over embedded document chunks."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.collection_name: str = settings.COLLECTION_NAME
        self.storage_dir: Path = settings.resolved_storage_dir

    def ensure_collection(self) -> None:
        """Create or verify the backing vector collection."""
        raise NotImplementedError("Vector collection setup is not implemented yet.")

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Store or update embedded chunks in the vector index."""
        raise NotImplementedError("Vector upsert pipeline is not implemented yet.")

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return top-k most similar chunks for a query vector."""
        raise NotImplementedError("Vector similarity search is not implemented yet.")

