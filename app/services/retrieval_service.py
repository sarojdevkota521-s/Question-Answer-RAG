"""Bilingual retrieval service coordinating query embedding, vector search, and reranking."""

import logging

from app.config import Settings
from app.schemas import RetrievedChunk
from app.services.embedding_service import EmbeddingService
from app.services.llm_client import LLMClient
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

_RERANK_SYSTEM_PROMPT = (
    "You are a bilingual (English and Hebrew) relevance ranker for a customer-support RAG system.\n"
    "Given a customer question and numbered document passages (which may be in English or Hebrew),\n"
    "rank the passages from MOST relevant to LEAST relevant for answering the question.\n"
    "A Hebrew passage that directly answers an English question (or vice versa) MUST be ranked at the top.\n"
    "Return JSON only: {\"ranked_indices\": [int, ...]} containing the 0-based indices ordered best first."
)


class RetrievalService:
    """Retrieves relevant English and Hebrew chunks for a customer question."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.llm_client = llm_client or LLMClient(settings)
        self.default_top_k: int = settings.TOP_K

    def vector_retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve top-k chunks purely by overall cosine similarity (baseline)."""
        limit = min(top_k or self.default_top_k, 5)
        query_embedding = self.embedding_service.embed_query(query)
        return self.vector_store.similarity_search(query_embedding, top_k=limit)

    def retrieve_bilingual_candidates(
        self,
        query: str,
        per_language_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Fetch top chunks from both English and Hebrew documents to avoid same-language bias."""
        query_embedding = self.embedding_service.embed_query(query)
        en_hits = self.vector_store.similarity_search(
            query_embedding,
            top_k=per_language_k,
            language="en",
        )
        he_hits = self.vector_store.similarity_search(
            query_embedding,
            top_k=per_language_k,
            language="he",
        )

        merged: dict[str, RetrievedChunk] = {}
        for item in en_hits + he_hits:
            existing = merged.get(item.chunk.chunk_id)
            if existing is None or item.score > existing.score:
                merged[item.chunk.chunk_id] = item

        if not merged:
            return self.vector_store.similarity_search(query_embedding, top_k=per_language_k)

        return sorted(merged.values(), key=lambda item: item.score, reverse=True)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank candidate passages using cross-lingual LLM relevance scoring."""
        if not candidates or top_k <= 0:
            return []
        if len(candidates) <= 1 or not self.llm_client.is_configured():
            return candidates[:top_k]

        passages_block = "\n\n".join(
            f"[{idx}] ({item.chunk.source_document}):\n{item.chunk.content}"
            for idx, item in enumerate(candidates)
        )
        user_prompt = (
            f"Question: {query}\n\n"
            f"Passages:\n{passages_block}\n\n"
            f"Return JSON with \"ranked_indices\" ordering the top {min(top_k, len(candidates))} most relevant indices best first."
        )

        try:
            result = self.llm_client.generate_json(_RERANK_SYSTEM_PROMPT, user_prompt)
            raw_indices = result.get("ranked_indices", [])
            ordered: list[RetrievedChunk] = []
            seen: set[int] = set()
            for idx in raw_indices:
                if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                    seen.add(idx)
                    ordered.append(candidates[idx])
                    if len(ordered) == top_k:
                        break
            for idx, item in enumerate(candidates):
                if len(ordered) == top_k:
                    break
                if idx not in seen:
                    seen.add(idx)
                    ordered.append(item)
            return ordered
        except Exception as exc:
            logger.warning("Reranking failed, falling back to vector order: %s", exc)
            return candidates[:top_k]

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_rerank: bool = True,
    ) -> list[RetrievedChunk]:
        """Retrieve and optionally rerank bilingual chunks for a customer question."""
        limit = min(top_k or self.default_top_k, 5)
        if not use_rerank:
            return self.vector_retrieve(query, top_k=limit)

        candidates = self.retrieve_bilingual_candidates(query, per_language_k=limit)
        return self.rerank(query, candidates, top_k=limit)
