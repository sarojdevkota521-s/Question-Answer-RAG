"""Unit tests for retrieval, reranking, and grounded answer services."""

from unittest.mock import MagicMock

from app.config import Settings
from app.schemas import DocumentChunk, RetrievedChunk
from app.services import AnswerService, RetrievalService


def _make_chunk(doc: str, lang: str, idx: int, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=f"{doc}::chunk_{idx}",
            source_document=doc,
            language=lang,  # type: ignore[arg-type]
            chunk_index=idx,
            content=text,
        ),
        score=score,
    )


def test_retrieval_merges_bilingual_results_and_reranks() -> None:
    settings = Settings(TOP_K=5)
    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1, 0.2, 0.3]

    en_hit = _make_chunk("en_04_warranty.md", "en", 0, "Zippers damaged by forcing...", 0.84)
    he_hit = _make_chunk("he_03_repair_lab.md", "he", 1, "החלפת רוכסן | 90 ₪", 0.79)

    mock_store = MagicMock()
    mock_store.similarity_search.side_effect = [[en_hit], [he_hit]]

    mock_llm = MagicMock()
    mock_llm.is_configured.return_value = True
    mock_llm.generate_json.return_value = {"ranked_indices": [1, 0]}

    service = RetrievalService(settings, mock_embedder, mock_store, llm_client=mock_llm)
    results = service.retrieve("How much does it cost to replace a zipper at the repair lab?")

    assert [r.chunk.source_document for r in results] == [
        "he_03_repair_lab.md",
        "en_04_warranty.md",
    ]


def test_rerank_falls_back_when_llm_errors() -> None:
    settings = Settings(TOP_K=5)
    mock_embedder = MagicMock()
    mock_store = MagicMock()
    mock_llm = MagicMock()
    mock_llm.is_configured.return_value = True
    mock_llm.generate_json.side_effect = RuntimeError("API down")

    c1 = _make_chunk("en_02_shipping_policy.md", "en", 0, "Standard delivery costs 25 NIS.", 0.90)
    c2 = _make_chunk("en_03_returns_and_refunds.md", "en", 0, "Return label costs 19 NIS.", 0.85)

    service = RetrievalService(settings, mock_embedder, mock_store, llm_client=mock_llm)
    reranked = service.rerank("delivery cost", [c1, c2], top_k=2)
    assert [r.chunk.source_document for r in reranked] == [
        "en_02_shipping_policy.md",
        "en_03_returns_and_refunds.md",
    ]


def test_answer_service_caps_sources_at_five_and_supports_hebrew() -> None:
    settings = Settings()
    mock_llm = MagicMock()
    mock_llm.generate_json.return_value = {
        "answer": "עלות ההשכרה היא 60 ₪ ליום.",
        "answerable": True,
        "used_indices": [0, 1, 2, 3, 4],
    }

    chunks = [
        _make_chunk("he_04_gear_rental.md", "he", i, f"chunk {i}", 0.9 - i * 0.01)
        for i in range(6)
    ]
    service = AnswerService(settings, llm_client=mock_llm)
    res = service.generate_answer("כמה עולה להשכיר אוהל זוגי ליום?", chunks)

    assert res.answerable is True
    assert res.answer == "עלות ההשכרה היא 60 ₪ ליום."
    assert len(res.sources) == 5
    assert res.sources[0].document == "he_04_gear_rental.md"
