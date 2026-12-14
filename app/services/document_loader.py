"""Document loader service for English and Hebrew Markdown files."""

import logging
import re
import unicodedata
from pathlib import Path

from app.config import Settings
from app.schemas import LanguageCode, LoadedDocument

logger = logging.getLogger(__name__)

_HEBREW_CHAR_RE = re.compile(r"[\u0590-\u05FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


class DocumentLoader:
    """Discovers and loads bilingual Markdown files from the documents directory.

    Each Markdown file is treated as an independent knowledge source; Hebrew
    documents are never assumed to be translations of English documents.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.documents_dir: Path = settings.resolved_documents_dir

    @staticmethod
    def detect_language(filename: str, content: str = "") -> LanguageCode:
        """Reliably identify language ('en', 'he', or 'unknown') from content and filename.

        Content script distribution is prioritized when text is present so that
        misnamed files are still classified accurately.
        """
        if content:
            hebrew_count = len(_HEBREW_CHAR_RE.findall(content))
            latin_count = len(_LATIN_CHAR_RE.findall(content))
            total_alpha = hebrew_count + latin_count
            if total_alpha > 0:
                hebrew_ratio = hebrew_count / total_alpha
                if hebrew_ratio >= 0.30:
                    return "he"
                if hebrew_ratio <= 0.10 and latin_count > 0:
                    return "en"
                return "unknown"

        lower_name = filename.lower()
        if lower_name.startswith("en_"):
            return "en"
        if lower_name.startswith("he_"):
            return "he"
        return "unknown"

    @staticmethod
    def extract_title(content: str) -> str | None:
        """Extract the first top-level Markdown heading ('# Title'), if present."""
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                return title or None
        return None

    @staticmethod
    def normalize_text(raw_text: str) -> str:
        """Normalize Unicode text and line endings while preserving Hebrew characters."""
        normalized = unicodedata.normalize("NFC", raw_text)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        return normalized.strip()

    def list_markdown_files(self) -> list[Path]:
        """Return sorted Markdown file paths under the configured documents directory."""
        if not self.documents_dir.exists() or not self.documents_dir.is_dir():
            return []
        return sorted(path for path in self.documents_dir.glob("*.md") if path.is_file())

    def load_file(self, file_path: Path) -> LoadedDocument | None:
        """Load a single UTF-8 Markdown file, returning None if empty or unreadable."""
        try:
            raw_text = file_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable document '%s': %s", file_path.name, exc)
            return None

        content = self.normalize_text(raw_text)
        if not content:
            logger.warning("Skipping empty document '%s'.", file_path.name)
            return None

        language = self.detect_language(file_path.name, content)
        title = self.extract_title(content)

        return LoadedDocument(
            source_document=file_path.name,
            file_path=str(file_path),
            language=language,
            title=title,
            content=content,
            metadata={
                "source_document": file_path.name,
                "language": language,
                "title": title or "",
            },
        )

    def load_documents(self) -> list[LoadedDocument]:
        """Load all valid Markdown documents from the configured directory."""
        markdown_files = self.list_markdown_files()
        if not markdown_files:
            logger.warning("No Markdown files found in '%s'.", self.documents_dir)
            return []

        documents: list[LoadedDocument] = []
        for file_path in markdown_files:
            loaded = self.load_file(file_path)
            if loaded is not None:
                documents.append(loaded)

        return documents
