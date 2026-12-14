"""Markdown-aware chunking service for bilingual RAG ingestion."""

from app.config import Settings
from app.schemas import DocumentChunk, LoadedDocument


class DocumentChunker:
    """Splits LoadedDocument records into overlapping chunks with section metadata."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chunk_size: int = settings.CHUNK_SIZE
        self.chunk_overlap: int = settings.CHUNK_OVERLAP

    def chunk_document(self, document: LoadedDocument) -> list[DocumentChunk]:
        """Split a single Markdown document into ordered DocumentChunk objects."""
        raise NotImplementedError("Document chunking pipeline is not implemented yet.")

    def chunk_documents(self, documents: list[LoadedDocument]) -> list[DocumentChunk]:
        """Split a collection of documents into chunks ready for embedding."""
        raise NotImplementedError("Batch document chunking is not implemented yet.")

