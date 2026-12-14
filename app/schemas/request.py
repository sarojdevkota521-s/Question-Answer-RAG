"""API request schemas for the Tavor Trail Gear RAG service."""

from typing import Literal

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """Incoming customer question payload."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Customer question in English or Hebrew.",
    )
    language: Literal["en", "he", "auto"] = Field(
        default="auto",
        description="Preferred response language, or 'auto' to match the question.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for the number of retrieved chunks.",
    )


class IngestRequest(BaseModel):
    """Configuration options for indexing Markdown documents."""

    force_reindex: bool = Field(
        default=False,
        description="Whether to rebuild the vector index from scratch.",
    )

