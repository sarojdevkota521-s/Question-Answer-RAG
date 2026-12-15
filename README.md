# Tavor Trail Gear — Bilingual RAG API

Simple FastAPI service for a bilingual (English & Hebrew) Retrieval-Augmented Generation (RAG) assistant that answers customer questions from Markdown knowledge-base documents.

## Features

- **`POST /ask`** endpoint returning `{ "answer", "answerable", "sources": [{ "document", "passage" }] }`
- Bilingual English & Hebrew support (including cross-lingual English questions answered from Hebrew documents)
- Local CPU embeddings (`intfloat/multilingual-e5-small`) stored in persistent ChromaDB (`storage/chroma/`)
- Bilingual candidate retrieval + cross-lingual LLM reranking
- Grounded answering with unanswerable detection (`answerable: false`)
- Evaluation script (`evaluate.py`) covering `questions.json` with before/after reranking comparison

## Setup & Running

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure `.env` with `GOOGLE_API_KEY` (or `GROQ_API_KEY` with `LLM_PROVIDER=groq`).
3. Ingest documents (also runs automatically on app startup if the vector store is empty):
   ```bash
   python -m app.ingest
   ```
4. Start the API server:
   ```bash
   uvicorn app.main:app --reload
   ```
5. Query `POST /ask`:
   ```bash
   curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "How much does standard delivery cost?"}'
   ```

## Evaluation & Tests

Run unit/API tests:
```bash
python -m pytest -v
```

Run end-to-end evaluation on `questions.json`:
```bash
python evaluate.py
```
