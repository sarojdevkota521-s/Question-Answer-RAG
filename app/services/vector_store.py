"""Persistent ChromaDB vector store for bilingual document chunks."""

from pathlib import Path
from typing import Any

import chromadb

from app.config import Settings
from app.schemas import DocumentChunk, LanguageCode, RetrievedChunk


class VectorStore:
    """Manages persistent ChromaDB storage and similarity search over document chunks."""

    def __init__(self, settings: Settings, persist_dir: Path | None = None) -> None:
        self.settings = settings
        self.collection_name: str = settings.COLLECTION_NAME
        self.persist_dir: Path = persist_dir or settings.resolved_chroma_dir
        self._client: chromadb.ClientAPI | None = None
        self._collection: chromadb.Collection | None = None

    def _get_client(self) -> chromadb.ClientAPI:
        """Lazily initialize the persistent ChromaDB client."""
        if self._client is None:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def ensure_collection(self) -> chromadb.Collection:
        """Create or retrieve the ChromaDB collection configured for cosine similarity."""
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    @staticmethod
    def _sanitize_metadata(chunk: DocumentChunk) -> dict[str, str | int | float | bool]:
        """Ensure all metadata values conform to ChromaDB primitive types."""
        sanitized: dict[str, str | int | float | bool] = {
            "source_document": chunk.source_document,
            "language": chunk.language,
            "section_heading": chunk.section_heading or "",
            "chunk_index": int(chunk.chunk_index),
        }
        for key, value in chunk.metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized

    def _delete_stale_document_chunks(
        self,
        collection: chromadb.Collection,
        chunks: list[DocumentChunk],
    ) -> None:
        """Remove obsolete chunks for re-ingested documents when chunk counts shrink."""
        active_ids_by_doc: dict[str, set[str]] = {}
        for chunk in chunks:
            active_ids_by_doc.setdefault(chunk.source_document, set()).add(chunk.chunk_id)

        for source_doc, active_ids in active_ids_by_doc.items():
            existing = collection.get(where={"source_document": source_doc}, include=[])
            existing_ids = existing.get("ids") or []
            stale_ids = [doc_id for doc_id in existing_ids if doc_id not in active_ids]
            if stale_ids:
                collection.delete(ids=stale_ids)

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Idempotently store or update embedded chunks in ChromaDB."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        collection = self.ensure_collection()
        self._delete_stale_document_chunks(collection, chunks)

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [self._sanitize_metadata(chunk) for chunk in chunks]

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return len(chunks)

    def count(self) -> int:
        """Return total number of stored chunks in the collection."""
        collection = self.ensure_collection()
        return collection.count()

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        language: LanguageCode | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k most similar chunks ordered by descending cosine similarity."""
        if top_k <= 0:
            return []

        collection = self.ensure_collection()
        if language is not None:
            matching = collection.get(where={"language": language}, include=[])
            total = len(matching.get("ids") or [])
        else:
            total = collection.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if language is not None:
            query_kwargs["where"] = {"language": language}

        raw: Any = collection.query(**query_kwargs)

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, distance in zip(ids, documents, metadatas, distances):
            meta_dict = dict(meta or {})
            language: LanguageCode = meta_dict.get("language", "unknown")
            if language not in ("en", "he", "unknown"):
                language = "unknown"

            section_raw = meta_dict.get("section_heading")
            section_heading = str(section_raw) if section_raw else None

            chunk = DocumentChunk(
                chunk_id=chunk_id,
                source_document=str(meta_dict.get("source_document", "")),
                language=language,
                section_heading=section_heading,
                chunk_index=int(meta_dict.get("chunk_index", 0)),
                content=doc_text or "",
                metadata=meta_dict,
            )
            similarity_score = max(0.0, 1.0 - float(distance))
            results.append(RetrievedChunk(chunk=chunk, score=similarity_score))

        return results
