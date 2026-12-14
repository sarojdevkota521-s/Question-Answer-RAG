"""CPU-compatible multilingual embedding service."""

import os
from threading import Lock
from typing import Any

# Avoid XetHub CAS transport errors on restricted networks; use standard HF HTTPS.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from app.config import Settings

_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}
_CACHE_LOCK = Lock()


class EmbeddingService:
    """Generates normalized dense embeddings for English and Hebrew text on CPU."""

    def __init__(
        self,
        settings: Settings,
        model: Any | None = None,
        batch_size: int = 32,
    ) -> None:
        self.settings = settings
        self.model_name: str = settings.EMBEDDING_MODEL
        self.device: str = settings.EMBEDDING_DEVICE
        self.dimension: int = settings.EMBEDDING_DIMENSION
        self.batch_size: int = batch_size
        self._injected_model = model

    @property
    def requires_e5_prefix(self) -> bool:
        """Return True when the configured model expects E5 query/passage prefixes."""
        return "e5" in self.model_name.lower()

    def _format_passage(self, text: str) -> str:
        """Apply the 'passage: ' prefix required by E5 models."""
        stripped = text.strip()
        if self.requires_e5_prefix and not stripped.lower().startswith("passage:"):
            return f"passage: {stripped}"
        return stripped

    def _format_query(self, query: str) -> str:
        """Apply the 'query: ' prefix required by E5 models."""
        stripped = query.strip()
        if self.requires_e5_prefix and not stripped.lower().startswith("query:"):
            return f"query: {stripped}"
        return stripped

    def _get_tokenizer_and_model(self) -> tuple[Any, Any]:
        """Lazily load and cache (tokenizer, model) once per (model_name, device)."""
        cache_key = (self.model_name, self.device)
        with _CACHE_LOCK:
            if cache_key not in _MODEL_CACHE:
                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModel.from_pretrained(self.model_name)
                model.to(self.device)
                model.eval()
                _MODEL_CACHE[cache_key] = (tokenizer, model)
            return _MODEL_CACHE[cache_key]

    @staticmethod
    def _mean_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Perform attention-mask-weighted mean pooling over token embeddings."""
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
        summed = torch.sum(last_hidden_states * mask_expanded, dim=1)
        counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return summed / counts

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode formatted texts into L2-normalized embedding vectors."""
        if self._injected_model is not None:
            vectors = self._injected_model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return [
                vector.tolist() if hasattr(vector, "tolist") else list(vector)
                for vector in vectors
            ]

        tokenizer, model = self._get_tokenizer_and_model()
        all_embeddings: list[list[float]] = []

        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start : start + self.batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                outputs = model(**encoded)
                pooled = self._mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
                normalized = F.normalize(pooled, p=2, dim=1)
                all_embeddings.extend(normalized.cpu().tolist())

        return all_embeddings

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of document passages into normalized embedding vectors."""
        if not texts:
            return []
        formatted = [self._format_passage(text) for text in texts]
        return self._encode_batch(formatted)

    def embed_query(self, query: str) -> list[float]:
        """Encode a single customer query into a normalized embedding vector."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")
        formatted = [self._format_query(query)]
        return self._encode_batch(formatted)[0]
