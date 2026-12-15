"""Answer generation service grounded in retrieved bilingual context."""

from app.config import Settings
from app.schemas import AnswerResponse, LanguageCode, RetrievedChunk, SourceReference
from app.services.document_loader import DocumentLoader
from app.services.llm_client import LLMClient

_ANSWER_SYSTEM_PROMPT = """You are a precise customer-support assistant for Tavor Trail Gear.
You receive a customer question (in English or Hebrew) and numbered context passages (which may be in English or Hebrew).

Follow these rules strictly:
1. Grounding: Use ONLY facts explicitly stated in the provided passages. Never guess, extrapolate, or use outside knowledge.
2. Unanswerable questions: If the passages do not contain the exact information needed to answer the question (for example, asking for a purchase price when only specifications or rental prices are mentioned), set "answerable" to false, set "used_indices" to [], and write a short, polite "answer" stating that the documents do not contain that information.
3. Language: ALWAYS write "answer" in the SAME language as the customer's question (English if the question is in English, Hebrew if the question is in Hebrew), even if the supporting passage is in the other language.
4. Conciseness: Keep "answer" short, clear, and direct.
5. Sources: In "used_indices", list the 0-based indices of the passages you actually used to answer, ordered best/most-supporting first (at most 5).

Return JSON only with this exact schema:
{
  "answer": "string",
  "answerable": true or false,
  "used_indices": [0, ...]
}"""

_NO_ANSWER_TEXT: dict[LanguageCode, str] = {
    "en": "I could not find that information in the provided documents.",
    "he": "לא מצאתי מידע על כך במסמכים הקיימים.",
    "unknown": "I could not find that information in the provided documents.",
}


class AnswerService:
    """Synthesizes grounded customer answers and detects unanswerable queries."""

    def __init__(self, settings: Settings, llm_client: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm_client = llm_client or LLMClient(settings)

    @staticmethod
    def detect_question_language(question: str) -> LanguageCode:
        """Detect whether the incoming question is English or Hebrew."""
        lang = DocumentLoader.detect_language("", question)
        return "he" if lang == "he" else "en"

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> AnswerResponse:
        """Generate a grounded answer from retrieved chunks using the configured LLM."""
        question_lang = self.detect_question_language(question)
        if not retrieved_chunks:
            return AnswerResponse(
                answer=_NO_ANSWER_TEXT[question_lang],
                answerable=False,
                sources=[],
            )

        candidates = retrieved_chunks[:5]
        passages_block = "\n\n".join(
            f"[{idx}] document={item.chunk.source_document}\n{item.chunk.content}"
            for idx, item in enumerate(candidates)
        )
        target_lang_name = "Hebrew" if question_lang == "he" else "English"
        user_prompt = (
            f"Question language: {target_lang_name}\n"
            f"Question: {question}\n\n"
            f"Passages:\n{passages_block}\n\n"
            f"Remember: write \"answer\" in {target_lang_name}. Return JSON only."
        )

        payload = self.llm_client.generate_json(_ANSWER_SYSTEM_PROMPT, user_prompt)
        answerable = bool(payload.get("answerable", False))
        answer_text = str(payload.get("answer") or "").strip()

        if not answerable:
            return AnswerResponse(
                answer=answer_text or _NO_ANSWER_TEXT[question_lang],
                answerable=False,
                sources=[],
            )

        sources: list[SourceReference] = []
        seen_indices: set[int] = set()
        raw_indices = payload.get("used_indices", [])
        if isinstance(raw_indices, list):
            for idx in raw_indices:
                if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen_indices:
                    seen_indices.add(idx)
                    chunk = candidates[idx].chunk
                    sources.append(
                        SourceReference(
                            document=chunk.source_document,
                            passage=chunk.content,
                        )
                    )
                    if len(sources) == 5:
                        break

        if not sources:
            sources = [
                SourceReference(
                    document=item.chunk.source_document,
                    passage=item.chunk.content,
                )
                for item in candidates
            ]

        return AnswerResponse(
            answer=answer_text or _NO_ANSWER_TEXT[question_lang],
            answerable=True,
            sources=sources[:5],
        )
