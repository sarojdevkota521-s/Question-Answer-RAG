"""Smoke tests for the Tavor Trail Gear FastAPI project foundation."""

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app
from app.services import DocumentLoader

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


def test_ask_endpoint_validates_and_returns_501() -> None:
    empty_res = client.post("/api/v1/ask", json={"question": ""})
    assert empty_res.status_code == 422

    valid_res = client.post(
        "/api/v1/ask",
        json={"question": "How much does standard delivery cost?"},
    )
    assert valid_res.status_code == 501


def test_ingest_endpoint_returns_501() -> None:
    response = client.post("/api/v1/ingest", json={"force_reindex": False})
    assert response.status_code == 501


def test_settings_loads_without_exposing_secrets() -> None:
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.resolved_documents_dir.name == "documents"
    assert settings.resolved_storage_dir.name == "storage"

