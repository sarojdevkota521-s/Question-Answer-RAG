# Tavor Trail Gear — Bilingual RAG API

A FastAPI service that answers customer questions in English or Hebrew from a small
Markdown knowledge base (`documents/`, 6 English + 6 Hebrew files). It retrieves
relevant passages with multilingual embeddings, reranks them with an LLM, and answers
**only** from those passages — if the answer is not in the documents, it says so
(`answerable: false`) instead of guessing.

```json
POST /ask  {"question": "..."}
→ {"answer": "...", "answerable": true,
   "sources": [{"document": "en_02_shipping_policy.md", "passage": "..."}]}
```

## Setup and run

From a fresh clone, five commands to a working `/ask` call (run the remaining steps
from the repository root):

```bash
git clone <repo-url> && cd <cloned-folder>
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "How much does standard delivery cost, and from what order value is it free?"}'
```

> Windows PowerShell: use `curl.exe` and escape the inner quotes in the JSON body:
> `-d '{\"question\": \"How much does standard delivery cost?\"}'`.

Before starting the server, open `.env` and set an LLM API key:

- `GOOGLE_API_KEY=...` — the default (`LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite`), or
- `GROQ_API_KEY=...` with `LLM_PROVIDER=groq`.

Notes:

- No separate ingestion step is needed: on startup, if the ChromaDB store
  (`storage/chroma/`) is empty, the app ingests `documents/` automatically.
  After editing documents later, re-ingest manually with `python -m app.ingest`.
- The first start downloads the embedding model and installs are heavy
  (`torch`), so give it a minute or two.
- Interactive docs: http://127.0.0.1:8000/docs · Health check: `GET /health`.

## Design

**Embedding model — `intfloat/multilingual-e5-small` (local, CPU).**
One model embeds both English and Hebrew into the same 384-dimensional space, which is
what makes cross-lingual retrieval possible (an English question can match a Hebrew
passage). It is small enough to run on CPU with no GPU and no embedding API cost, and
it needs no extra key. I use it through `transformers`/`torch` directly, mean-pool and
L2-normalise the vectors, and follow E5's convention of prefixing passages with
`"passage: "` and queries with `"query: "`.

**Vector store — ChromaDB (persistent, local).**
ChromaDB runs embedded in-process and persists to `storage/chroma/`, so there is no
separate database server to set up for this exercise. I use cosine distance, and store
`source_document`, `language`, `section_heading`, and `chunk_index` as metadata —
the `language` field matters because retrieval filters by it (see below). Chunk IDs are
deterministic (`<document>::chunk_<n>`) and upserts are idempotent, so re-running
ingestion updates rather than duplicates data.

**Chunking — Markdown-aware, ~200 estimated tokens, 30 overlap.**
Documents are split with LangChain's `RecursiveCharacterTextSplitter` using separators
that prefer Markdown headings, then paragraphs, then sentences, then words. Sizing is
in *estimated multilingual tokens* (Hebrew ≈ 1 token per 3 characters, Latin ≈ 1 per 4)
rather than characters, because Hebrew packs more meaning per character and I wanted
English and Hebrew chunks to be comparable in size. 200 tokens keeps each chunk focused
on one fact (a price, a warranty period, a branch's hours) while staying well under
E5's 512-token limit, and the 30-token overlap avoids losing an answer that straddles a
paragraph break. Each chunk keeps the title of the section it came from.

**Retrieval and LLM — per-language candidates, LLM rerank, grounded answer.**
For each question I fetch the top 5 chunks from English documents *and* the top 5 from
Hebrew documents separately, merge them, and have the LLM rerank the merged list
(`gemini-3.5-flash-lite` by default via the Google GenAI SDK, temperature 0, JSON mode;
a Groq model is supported as an alternative, and Gemini falls back through
`gemini-3.5-flash` / `gemini-3.1-flash-lite` on 429/503 errors). The same LLM then writes
the answer from the top 5 passages in JSON form — `{answer, answerable, used_indices}` —
under a strict prompt: use only the passages, say it is not in the documents if the fact
is absent, and answer in the language of the question. The server turns `used_indices`
back into `sources`, so every claim is traceable to a passage.

## Results

Reproduce with `python evaluate.py`. It embeds each question, retrieves with and without
reranking, and generates an answer. "Correct" below means the answer text contains the
expected fact **and** the returned source is the expected document (for q6:
`answerable: false`).

| ID | Question | System answer | Source | Correct? |
|---|---|---|---|---|
| q1 | How much does standard delivery cost, and from what order value is it free? | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | `en_02_shipping_policy.md` | ✅ Yes |
| q2 | I am a Summit Club member. How many days do I have to return an item? | As a Summit Club member, you have 30 days to return an item. | `en_03_returns_and_refunds.md` | ✅ Yes |
| q3 | מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי? | שעות הפתיחה של סניף באר שבע בימים ראשון עד חמישי הן 9:30 עד 19:00. | `he_01_branches_and_pickup.md` | ✅ Yes |
| q4 | כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית? | השכרת אוהל זוגי עולה 60 ₪ ליום, ותקופת ההשכרה המינימלית היא 2 ימים. | `he_04_gear_rental.md` | ✅ Yes |
| q5 | How much does it cost to replace a zipper at the repair lab? | It costs 90 NIS to replace a zipper at the repair lab. | `he_03_repair_lab.md` | ✅ Yes |
| q6 | What is the purchase price of the Ridgeline Aravah 2 tent? | I'm sorry, but the provided documents do not contain the purchase price of the Ridgeline Aravah 2 tent. (`answerable: false`) | — | ✅ Yes |

**Score: 6/6.** Reranking raised the retrieval source hit rate from **4/5 before to 5/5
after** — the only miss before reranking was q5, the cross-lingual question (details in
the decision log). Unit/API tests: `python -m pytest -q` → 16 passed.

## Decision log

**1. Run embeddings locally on CPU instead of calling an embedding API.** The corpus is
only 12 short documents, so a hosted embedding service felt like overkill — and it would
have meant another key and another thing that can fail. `multilingual-e5-small` handles
Hebrew well enough for this size of problem, downloads once, and then everything works
offline except the answer LLM. The price is a heavy install (`torch`) and slower first
startup, which I accepted.

**2. Retrieve candidates per language, then rerank with the LLM.** My first version took
the plain top-5 by cosine similarity across all chunks, and English chunks kept crowding
out Hebrew ones for English questions. So now I reserve retrieval slots for each language
(top 5 English + top 5 Hebrew), merge them, and let the LLM reorder them. The LLM already
had to be in the loop for answering, and it judges "does this Hebrew passage answer this
English question?" better than embedding similarity does. It costs an extra API call per
question, but on a corpus this small that tradeoff is fine.

**3. Have the LLM return structured JSON (`answer`, `answerable`, `used_indices`) instead
of free text.** I originally imagined parsing sources out of a paragraph, which is fragile.
Asking for indices lets the server attach the exact passages as `sources`, and the
`answerable` flag gives a clean way to say "not in the documents" — I made the prompt
strict about never using outside knowledge, and added a hard-coded fallback message in the
question's language if the LLM ever returns nothing usable.

**One thing that did not work: plain cosine top-5 retrieval for cross-lingual questions.**
In the evaluation, the "before reranking" baseline missed q5 (zipper repair price, which
exists only in `he_03_repair_lab.md`): the top 5 were the English warranty and returns
documents that merely mention zippers, so the Hebrew passage never reached the answerer.
That failure is what pushed me to the per-language candidate retrieval plus reranking in
decision 2, after which the source hit rate went from 4/5 to 5/5.

## Limitations

What I would improve with more time:

- **False "not in documents" on tricky paraphrases.** Retrieval is purely dense-vector —
  there is no keyword/BM25 component, so exact model names and numbers depend entirely on
  embeddings, and the LLM occasionally judges a relevant passage insufficient and answers
  `answerable: false` even when the fact is present. A hybrid search and a calibrated
  relevance threshold, tuned on a larger question set than these 6, would help.
- **Two LLM calls per question** (rerank + answer): latency, cost, and two chances for the
  model to have a bad day despite temperature 0. A small local multilingual cross-encoder
  reranker would remove one call and work offline.
- **Table-aware chunking.** Fixed-size splitting can cut a warranty/price table so the
  header row ends up in the previous chunk; keeping tables intact (or repeating the header
  in each chunk) would be safer.
- **Approximate token counting.** My EN/HE token estimator is a heuristic, not the real
  E5 tokenizer, so chunk sizes drift a bit from what the model sees.
- **No-list is a blunt instrument.** The answerer always gets 5 passages even for
  unanswerable questions and must decide on its own; a score-based cutoff before answering
  would make the "not in the documents" behaviour more predictable.
- **Operational basics are missing:** no auth/rate limiting, the store auto-ingests only
  when empty (so edited documents need a manual `python -m app.ingest`), language is
  detected by script (Hebrew characters) rather than a real detector, and everything runs
  single-process with a local ChromaDB file.

## Time spent

Roughly 7 hours, spread over two days.
