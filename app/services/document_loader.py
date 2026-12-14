"""Document loader service for English and Hebrew Markdown files."""

from pathlib import Path

from app.config import Settings
from app.schemas import LanguageCode, LoadedDocument


class DocumentLoader:
    """Discovers and loads bilingual Markdown files from the documents directory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.documents_dir: Path = settings.resolved_documents_dir

    @staticmethod
    def detect_language(filename: str, content: str = "") -> LanguageCode:
        """Infer document language ('en' or 'he') from filename convention or content."""
        lower_name = filename.lower()
        if lower_name.startswith("en_"):
            return "en"
        if lower_name.startswith("he_"):
            return "he"
        if any("\u0590" <= ch <= "\u05ff" for ch in content):
            return "he"
        return "en" if content else "unknown"

    def list_markdown_files(self) -> list[Path]:
        """Return sorted Markdown file paths under the configured documents directory."""
        if not self.documents_dir.exists():
            return []
        return sorted(self.documents_dir.glob("*.md"))

    def load_documents(self) -> list[LoadedDocument]:
        """Load and normalize all Markdown documents into LoadedDocument records."""
        raise NotImplementedError("Document loading pipeline is not implemented yet.")

