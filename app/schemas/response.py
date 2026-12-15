"""API response schemas for the Tavor Trail Gear RAG service."""

from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """Citation to a retrieved Markdown chunk supporting an answer."""

    document: str
    passage: str


class AnswerResponse(BaseModel):
    """Structured answer returned to the customer."""

    answer: str
    answerable: bool = Field(
        ...,
        description="True when the knowledge base supports answering the question.",
    )
    sources: list[SourceReference] = Field(default_factory=list, max_length=5)


class IngestResponse(BaseModel):
    """Summary returned after document ingestion and indexing."""

    status: str
    documents_processed: int = 0
    chunks_indexed: int = 0
    collection_name: str


class HealthResponse(BaseModel):
    """Service health and readiness metadata."""

    status: str
    app_name: str
    version: str
    documents_dir_exists: bool
    document_count: int
    embedding_model: str
    embedding_device: str
    collection_name: str

