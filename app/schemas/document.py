"""Internal data models for documents, chunks, and retrieval results."""

from typing import Any, Literal

from pydantic import BaseModel, Field

LanguageCode = Literal["en", "he", "unknown"]


class LoadedDocument(BaseModel):
    """Represents a raw Markdown document loaded from disk."""

    source_document: str = Field(..., description="Filename of the source Markdown document.")
    file_path: str = Field(..., description="Path to the source document on disk.")
    language: LanguageCode = Field(default="unknown", description="Detected document language.")
    title: str | None = Field(default=None, description="Optional top-level Markdown heading.")
    content: str = Field(..., description="Full normalized Markdown text content.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """Represents a chunk produced from a LoadedDocument."""

    chunk_id: str = Field(..., description="Unique identifier for the chunk.")
    source_document: str = Field(..., description="Source Markdown filename.")
    language: LanguageCode = Field(default="unknown", description="Language of the source document.")
    section_heading: str | None = Field(default=None, description="Nearest Markdown section heading.")
    chunk_index: int = Field(..., ge=0, description="Zero-based index of the chunk within the document.")
    content: str = Field(..., description="Chunk text content.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Represents a chunk returned from vector/hybrid retrieval with its relevance score."""

    chunk: DocumentChunk
    score: float = Field(..., description="Similarity or relevance score.")

