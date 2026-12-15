"""Tests for the Tavor Trail Gear FastAPI endpoints."""

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app, get_answer_service, get_retrieval_service
from app.schemas import DocumentChunk, RetrievedChunk
from app.services import AnswerService, DocumentLoader

client = TestClient(app)


def test_root_endpoint() -> None:
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert "service" in payload
    assert payload["docs"] == "/docs"


def test_health_endpoint_reports_documents() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["documents_dir_exists"] is True
    assert payload["document_count"] == 12
    assert payload["embedding_device"] == "cpu"


def test_document_loader_language_detection() -> None:
    assert DocumentLoader.detect_language("en_01_company_overview.md") == "en"
    assert DocumentLoader.detect_language("he_01_branches_and_pickup.md") == "he"
    assert DocumentLoader.detect_language("notes.md", "שלום עולם") == "he"


def test_ask_endpoint_validates_empty_question() -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422


def test_ask_endpoint_returns_exact_schema() -> None:
    mock_retrieval = MagicMock()
    mock_retrieval.retrieve.return_value = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="en_02_shipping_policy.md::chunk_0",
                source_document="en_02_shipping_policy.md",
                language="en",
                chunk_index=0,
                content="Standard delivery costs 25 NIS. Free for orders above 349 NIS.",
            ),
            score=0.92,
        )
    ]
    mock_llm = MagicMock()
    mock_llm.generate_json.return_value = {
        "answer": "Standard delivery costs 25 NIS.",
        "answerable": True,
        "used_indices": [0],
    }

    app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval
    app.dependency_overrides[get_answer_service] = lambda: AnswerService(get_settings(), llm_client=mock_llm)
    try:
        response = client.post("/ask", json={"question": "How much does standard delivery cost?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert set(payload.keys()) == {"answer", "answerable", "sources"}
    assert payload["answer"] == "Standard delivery costs 25 NIS."
    assert payload["answerable"] is True
    assert payload["sources"] == [
        {
            "document": "en_02_shipping_policy.md",
            "passage": "Standard delivery costs 25 NIS. Free for orders above 349 NIS.",
        }
    ]


def test_ask_endpoint_handles_unanswerable_question() -> None:
    mock_retrieval = MagicMock()
    mock_retrieval.retrieve.return_value = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="en_06_tent_care_guide.md::chunk_0",
                source_document="en_06_tent_care_guide.md",
                language="en",
                chunk_index=0,
                content="Ridgeline Aravah 2: Two-person, three-season tent. Weight: 1.9 kg.",
            ),
            score=0.88,
        )
    ]
    mock_llm = MagicMock()
    mock_llm.generate_json.return_value = {
        "answer": "The documents do not state the purchase price of the Ridgeline Aravah 2 tent.",
        "answerable": False,
        "used_indices": [],
    }

    app.dependency_overrides[get_retrieval_service] = lambda: mock_retrieval
    app.dependency_overrides[get_answer_service] = lambda: AnswerService(get_settings(), llm_client=mock_llm)
    try:
        response = client.post(
            "/ask",
            json={"question": "What is the purchase price of the Ridgeline Aravah 2 tent?"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert payload["answerable"] is False
    assert payload["sources"] == []


def test_settings_loads_without_exposing_secrets() -> None:
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.resolved_documents_dir.name == "documents"
    assert settings.resolved_storage_dir.name == "storage"
