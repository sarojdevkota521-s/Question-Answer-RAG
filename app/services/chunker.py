"""Markdown-aware chunking service for bilingual RAG ingestion."""

import math
import re
from collections.abc import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.schemas import DocumentChunk, LoadedDocument

_TOKEN_PART_RE = re.compile(r"[\u0590-\u05FF]+|[A-Za-z0-9_]+|[^\s\w]")
_HEBREW_RE = re.compile(r"[\u0590-\u05FF]")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def estimate_multilingual_tokens(text: str) -> int:
    """Estimate subword token count offline for English and Hebrew text.

    Approximates SentencePiece/WordPiece tokenization used by multilingual E5:
    - Hebrew words are split roughly every 3 characters (accounting for prefixes/roots).
    - Latin/alphanumeric words are split roughly every 4 characters.
    - Punctuation and symbols count as 1 token each.
    """
    if not text:
        return 0

    total = 0
    for part in _TOKEN_PART_RE.findall(text):
        if _HEBREW_RE.search(part):
            total += max(1, math.ceil(len(part) / 3))
        elif part.isalnum() or "_" in part:
            total += max(1, math.ceil(len(part) / 4))
        else:
            total += 1
    return total


class DocumentChunker:
    """Splits LoadedDocument records into overlapping chunks with preserved metadata."""

    _MARKDOWN_SEPARATORS = [
        "\n## ",
        "\n### ",
        "\n#### ",
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        " ",
        "",
    ]

    def __init__(
        self,
        settings: Settings,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        self.settings = settings
        self.chunk_size: int = settings.CHUNK_SIZE
        self.chunk_overlap: int = settings.CHUNK_OVERLAP
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

        self._token_counter = token_counter or estimate_multilingual_tokens
        self._splitter = RecursiveCharacterTextSplitter(
            separators=self._MARKDOWN_SEPARATORS,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=self._token_counter,
            is_separator_regex=False,
            keep_separator=True,
        )

    @staticmethod
    def build_chunk_id(source_document: str, chunk_index: int) -> str:
        """Build a deterministic, stable chunk identifier."""
        return f"{source_document}::chunk_{chunk_index}"

    @staticmethod
    def _extract_section_heading(chunk_text: str, fallback_heading: str | None) -> str | None:
        """Find the latest Markdown heading inside a chunk or retain the previous heading."""
        matches = _HEADING_RE.findall(chunk_text)
        if matches:
            return matches[-1].strip()
        return fallback_heading

    def chunk_document(self, document: LoadedDocument) -> list[DocumentChunk]:
        """Split a single Markdown document into ordered DocumentChunk objects."""
        content = document.content.strip()
        if not content:
            return []

        raw_chunks = [part.strip() for part in self._splitter.split_text(content) if part.strip()]
        chunks: list[DocumentChunk] = []
        current_heading: str | None = document.title

        for idx, chunk_text in enumerate(raw_chunks):
            heading_in_chunk = self._extract_section_heading(chunk_text, current_heading)
            chunk_id = self.build_chunk_id(document.source_document, idx)
            token_estimate = self._token_counter(chunk_text)

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source_document=document.source_document,
                    language=document.language,
                    section_heading=heading_in_chunk,
                    chunk_index=idx,
                    content=chunk_text,
                    metadata={
                        "source_document": document.source_document,
                        "language": document.language,
                        "section_heading": heading_in_chunk or "",
                        "chunk_index": idx,
                        "token_count_estimate": token_estimate,
                    },
                )
            )
            current_heading = heading_in_chunk

        return chunks

    def chunk_documents(self, documents: list[LoadedDocument]) -> list[DocumentChunk]:
        """Split a collection of documents into chunks ready for embedding."""
        all_chunks: list[DocumentChunk] = []
        for document in documents:
            all_chunks.extend(self.chunk_document(document))
        return all_chunks
