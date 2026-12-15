"""FastAPI application entrypoint for the Tavor Trail Gear bilingual RAG API."""

from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, status

from app.config import Settings, get_settings
from app.ingest import ingest_documents
from app.schemas import AnswerResponse, HealthResponse, QuestionRequest
from app.services import (
    AnswerService,
    DocumentLoader,
    EmbeddingService,
    RetrievalService,
    VectorStore,
)


@lru_cache
def get_vector_store() -> VectorStore:
    """Return a cached VectorStore instance."""
    return VectorStore(get_settings())


@lru_cache
def get_retrieval_service() -> RetrievalService:
    """Return a cached RetrievalService instance."""
    settings = get_settings()
    return RetrievalService(
        settings=settings,
        embedding_service=EmbeddingService(settings),
        vector_store=get_vector_store(),
    )


@lru_cache
def get_answer_service() -> AnswerService:
    """Return a cached AnswerService instance."""
    return AnswerService(get_settings())


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize storage and ensure documents are indexed on startup."""
    settings = get_settings()
    settings.resolved_storage_dir.mkdir(parents=True, exist_ok=True)
    vector_store = get_vector_store()
    if vector_store.count() == 0 and DocumentLoader(settings).list_markdown_files():
        ingest_documents(settings)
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

    @application.post("/ask", response_model=AnswerResponse, tags=["rag"])
    def ask_question(
        payload: QuestionRequest,
        retrieval_service: RetrievalService = Depends(get_retrieval_service),
        answer_service: AnswerService = Depends(get_answer_service),
    ) -> AnswerResponse:
        """Answer a customer question in English or Hebrew from indexed documents."""
        try:
            retrieved_chunks = retrieval_service.retrieve(payload.question)
            return answer_service.generate_answer(payload.question, retrieved_chunks)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return application


app = create_app()
