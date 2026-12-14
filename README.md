# Tavor Trail Gear — Bilingual RAG API

Modular FastAPI application for a bilingual (English & Hebrew) Retrieval-Augmented Generation (RAG) assistant that answers customer questions from Markdown knowledge-base documents.

> **Status:** Stage 2 complete — bilingual Markdown document loading, token-aware chunking, CPU multilingual embedding (`intfloat/multilingual-e5-small`), persistent ChromaDB storage, and the ingestion workflow (`python -m app.ingest`) are implemented. The `/api/v1/ask` endpoint and LLM answer generation remain stubbed for the next stage.

## Project Structure

```text
MATAT/
├── documents/                   # 6 English + 6 Hebrew Markdown documents
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI app factory, lifespan, health & stubbed endpoints
│   ├── config.py                # Environment-driven Pydantic Settings (no hardcoded secrets)
│   ├── ingest.py                # Single ingestion workflow & CLI (`python -m app.ingest`)
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── document.py          # LoadedDocument, DocumentChunk, RetrievedChunk DTOs
│   │   ├── request.py           # QuestionRequest, IngestRequest
│   │   └── response.py          # AnswerResponse, SourceReference, IngestResponse, HealthResponse
│   └── services/
│       ├── __init__.py
│       ├── document_loader.py   # UTF-8 Markdown loader & EN/HE detection
│       ├── chunker.py           # ~500-token, ~80-token-overlap Markdown chunker
│       ├── embedding_service.py # CPU multilingual-e5-small embeddings with E5 prefixes
│       ├── vector_store.py      # Persistent ChromaDB collection & cosine similarity search
│       ├── retrieval_service.py # Retrieval coordinator (next stage)
│       └── answer_service.py    # Grounded answer generator (next stage)
├── storage/                     # Local persistent ChromaDB store (`storage/chroma`, ignored by Git)
├── tests/
│   ├── test_app.py              # FastAPI foundation smoke tests
│   └── test_ingestion.py        # Stage 2 ingestion unit & workflow tests
├── .env                         # Local environment variables (ignored by Git)
├── .env.example                 # Safe environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

## Running the Ingestion Pipeline

1. Ensure dependencies are installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the ingestion pipeline from the repository root:
   ```bash
   python -m app.ingest
   ```
   This loads all `.md` files from `documents/`, splits them into ~500-token chunks with ~80-token overlap, computes normalized `intfloat/multilingual-e5-small` embeddings on CPU with `"passage: "` prefixes, and idempotently upserts them into persistent ChromaDB storage under `storage/chroma/`.

## Running Tests

```bash
python -m pytest -v
```

