"""Answer generation service grounded in retrieved bilingual context."""

from app.config import Settings
from app.schemas import AnswerResponse, LanguageCode, RetrievedChunk


class AnswerService:
    """Synthesizes grounded customer answers and detects unanswerable queries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider: str = settings.LLM_PROVIDER
        self.model_name: str = settings.LLM_MODEL

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
        target_language: LanguageCode | str = "auto",
    ) -> AnswerResponse:
        """Generate a grounded answer from retrieved chunks using a free-tier LLM."""
        raise NotImplementedError("Answer generation pipeline is not implemented yet.")

