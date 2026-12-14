"""Unit tests for Stage 2 ingestion pipeline components."""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from app.config import Settings
from app.ingest import ingest_documents
from app.schemas import DocumentChunk
from app.services.chunker import DocumentChunker, estimate_multilingual_tokens
from app.services.document_loader import DocumentLoader
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


def test_load_all_12_documents_and_handle_empty_file(tmp_path: Path) -> None:
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "en_sample.md").write_text("# Shipping\n\nStandard delivery costs 25 NIS.", encoding="utf-8")
    (doc_dir / "he_sample.md").write_text("# מעבדה\n\nהחלפת רוכסן עולה 90 ש\"ח.", encoding="utf-8")
    (doc_dir / "empty.md").write_text("   \n\t  ", encoding="utf-8")

    settings = Settings(DOCUMENTS_DIR=doc_dir)
    loader = DocumentLoader(settings)
    docs = loader.load_documents()

    assert len(docs) == 2
    assert [d.source_document for d in docs] == ["en_sample.md", "he_sample.md"]
    assert docs[0].language == "en"
    assert docs[1].language == "he"
    assert "90 ש\"ח" in docs[1].content


def test_real_documents_directory_loads_6_en_6_he() -> None:
    settings = Settings()
    loader = DocumentLoader(settings)
    docs = loader.load_documents()

    assert len(docs) == 12
    assert sum(1 for d in docs if d.language == "en") == 6
    assert sum(1 for d in docs if d.language == "he") == 6


def test_chunker_preserves_metadata_and_unicode() -> None:
    settings = Settings(CHUNK_SIZE=120, CHUNK_OVERLAP=20)
    loader = DocumentLoader(settings)
    docs = loader.load_documents()

    chunker = DocumentChunker(settings)
    chunks = chunker.chunk_documents(docs)

    assert len(chunks) > len(docs)
    for chunk in chunks:
        assert chunk.source_document
        assert chunk.metadata["source_document"] == chunk.source_document
        assert chunk.chunk_id == f"{chunk.source_document}::chunk_{chunk.chunk_index}"
        assert estimate_multilingual_tokens(chunk.content) > 0


def test_embedding_service_applies_e5_prefixes_and_normalizes() -> None:
    mock_model = MagicMock()
    mock_model.encode.side_effect = [
        np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float32),
        np.array([[0.0, 1.0]], dtype=np.float32),
    ]

    settings = Settings(EMBEDDING_MODEL="intfloat/multilingual-e5-small", EMBEDDING_DEVICE="cpu")
    service = EmbeddingService(settings, model=mock_model)

    passages = service.embed_texts(["Hello world", "שלום עולם"])
    assert len(passages) == 2
    first_call_args = mock_model.encode.call_args_list[0].args[0]
    assert first_call_args == ["passage: Hello world", "passage: שלום עולם"]
    assert mock_model.encode.call_args_list[0].kwargs["normalize_embeddings"] is True

    query_vec = service.embed_query("מה מחיר תיקון רוכסן?")
    assert len(query_vec) == 2
    second_call_args = mock_model.encode.call_args_list[1].args[0]
    assert second_call_args == ["query: מה מחיר תיקון רוכסן?"]


def test_vector_store_upsert_is_idempotent_and_searchable(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    settings = Settings(CHROMA_PERSIST_DIR=chroma_dir, COLLECTION_NAME="test_docs")
    store = VectorStore(settings)

    chunks = [
        DocumentChunk(
            chunk_id="en_02_shipping_policy.md::chunk_0",
            source_document="en_02_shipping_policy.md",
            language="en",
            section_heading="Standard delivery",
            chunk_index=0,
            content="Standard delivery costs 25 NIS.",
            metadata={"source_document": "en_02_shipping_policy.md", "language": "en", "chunk_index": 0},
        ),
        DocumentChunk(
            chunk_id="he_03_repair_lab.md::chunk_0",
            source_document="he_03_repair_lab.md",
            language="he",
            section_heading="מחירון",
            chunk_index=0,
            content="החלפת רוכסן עולה 90 ₪.",
            metadata={"source_document": "he_03_repair_lab.md", "language": "he", "chunk_index": 0},
        ),
    ]
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    assert store.upsert_chunks(chunks, embeddings) == 2
    assert store.count() == 2

    # Re-running upsert with the same chunks must not insert duplicates
    assert store.upsert_chunks(chunks, embeddings) == 2
    assert store.count() == 2

    results = store.similarity_search([0.0, 0.99, 0.0], top_k=1)
    assert len(results) == 1
    assert results[0].chunk.source_document == "he_03_repair_lab.md"
    assert results[0].chunk.language == "he"
    assert results[0].score > 0.9


def test_ingest_documents_workflow_with_mocked_embedder(tmp_path: Path, monkeypatch) -> None:
    chroma_dir = tmp_path / "chroma"
    settings = Settings(CHROMA_PERSIST_DIR=chroma_dir, COLLECTION_NAME="test_ingest")

    def fake_embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(i + 1), 0.5, 0.25] for i, _ in enumerate(texts)]

    monkeypatch.setattr(EmbeddingService, "embed_texts", fake_embed_texts)

    stats = ingest_documents(settings)
    assert stats.total_documents == 12
    assert stats.english_documents == 6
    assert stats.hebrew_documents == 6
    assert stats.total_chunks >= 12
    assert stats.stored_chunks_in_collection == stats.total_chunks

    # Running ingestion a second time must keep collection count identical (no duplicates)
    stats_again = ingest_documents(settings)
    assert stats_again.stored_chunks_in_collection == stats.total_chunks
