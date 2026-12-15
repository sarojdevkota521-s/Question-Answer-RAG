"""API request schemas for the Tavor Trail Gear RAG service."""

from pydantic import BaseModel, Field, field_validator


class QuestionRequest(BaseModel):
    """Incoming customer question payload."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Customer question in English or Hebrew.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Ensure question contains non-whitespace characters."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class IngestRequest(BaseModel):
    """Configuration options for indexing Markdown documents."""

    force_reindex: bool = Field(
        default=False,
        description="Whether to rebuild the vector index from scratch.",
    )

