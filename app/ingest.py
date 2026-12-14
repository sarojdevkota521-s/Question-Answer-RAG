"""Document ingestion pipeline for Tavor Trail Gear bilingual RAG."""

import logging
from dataclasses import dataclass

from app.config import Settings, get_settings
from app.services.chunker import DocumentChunker
from app.services.document_loader import DocumentLoader
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionStats:
    """Summary metrics produced by an ingestion run."""

    total_documents: int
    english_documents: int
    hebrew_documents: int
    unknown_language_documents: int
    total_chunks: int
    stored_chunks_in_collection: int
    embedding_model: str
    vector_db_location: str
    collection_name: str


def ingest_documents(settings: Settings | None = None) -> IngestionStats:
    """Load Markdown documents, chunk them, embed on CPU, and store in ChromaDB."""
    cfg = settings or get_settings()

    loader = DocumentLoader(cfg)
    documents = loader.load_documents()
    if not documents:
        raise RuntimeError(
            f"No valid Markdown documents were loaded from '{cfg.resolved_documents_dir}'."
        )

    chunker = DocumentChunker(cfg)
    chunks = chunker.chunk_documents(documents)
    if not chunks:
        raise RuntimeError("Document chunking produced zero chunks.")

    embedding_service = EmbeddingService(cfg)
    embeddings = embedding_service.embed_texts([chunk.content for chunk in chunks])

    vector_store = VectorStore(cfg)
    vector_store.upsert_chunks(chunks, embeddings)

    en_count = sum(1 for doc in documents if doc.language == "en")
    he_count = sum(1 for doc in documents if doc.language == "he")
    unknown_count = sum(1 for doc in documents if doc.language == "unknown")

    stats = IngestionStats(
        total_documents=len(documents),
        english_documents=en_count,
        hebrew_documents=he_count,
        unknown_language_documents=unknown_count,
        total_chunks=len(chunks),
        stored_chunks_in_collection=vector_store.count(),
        embedding_model=embedding_service.model_name,
        vector_db_location=str(vector_store.persist_dir),
        collection_name=vector_store.collection_name,
    )

    print("=== Tavor Trail Gear Ingestion Complete ===")
    print(f"Total documents loaded : {stats.total_documents}")
    print(f"English documents      : {stats.english_documents}")
    print(f"Hebrew documents       : {stats.hebrew_documents}")
    if stats.unknown_language_documents:
        print(f"Unknown language docs  : {stats.unknown_language_documents}")
    print(f"Total chunks created   : {stats.total_chunks}")
    print(f"Total stored in Chroma : {stats.stored_chunks_in_collection}")
    print(f"Embedding model        : {stats.embedding_model}")
    print(f"Vector DB location     : {stats.vector_db_location}")
    print(f"Collection name        : {stats.collection_name}")

    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ingest_documents()

