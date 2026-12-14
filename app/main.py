"""FastAPI application entrypoint for the Tavor Trail Gear bilingual RAG API."""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status

from app.config import Settings, get_settings
from app.schemas import (
    AnswerResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QuestionRequest,
)
from app.services import DocumentLoader


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize required local directories on application startup."""
    settings = get_settings()
    settings.resolved_storage_dir.mkdir(parents=True, exist_ok=True)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        description="Bilingual (English & Hebrew) RAG API for Tavor Trail Gear.",
        lifespan=lifespan,
    )

    @application.get("/", tags=["system"])
    def root(cfg: Settings = Depends(get_settings)) -> dict[str, str]:
        """Return basic API metadata and documentation link."""
        return {
            "service": cfg.APP_NAME,
            "version": cfg.APP_VERSION,
            "docs": "/docs",
        }

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check(cfg: Settings = Depends(get_settings)) -> HealthResponse:
        """Report service readiness and discovered Markdown document count."""
        loader = DocumentLoader(cfg)
        markdown_files = loader.list_markdown_files()
        return HealthResponse(
            status="ok",
            app_name=cfg.APP_NAME,
            version=cfg.APP_VERSION,
            documents_dir_exists=cfg.resolved_documents_dir.exists(),
            document_count=len(markdown_files),
            embedding_model=cfg.EMBEDDING_MODEL,
            embedding_device=cfg.EMBEDDING_DEVICE,
            collection_name=cfg.COLLECTION_NAME,
        )

    @application.post(
        "/api/v1/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        tags=["rag"],
    )
    def ingest_documents(_: IngestRequest) -> IngestResponse:
        """Placeholder endpoint for loading, chunking, embedding, and indexing documents."""
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Document ingestion pipeline is not implemented yet.",
        )

    @application.post(
        "/api/v1/ask",
        response_model=AnswerResponse,
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        tags=["rag"],
    )
    def ask_question(_: QuestionRequest) -> AnswerResponse:
        """Placeholder endpoint for answering bilingual customer questions."""
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Question-answering RAG pipeline is not implemented yet.",
        )

    return application


app = create_app()

