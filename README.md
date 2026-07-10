# RAG Learning Project

A complete, minimal Retrieval-Augmented Generation (RAG) application built
for **learning purposes**. It ingests PDF documents, stores embeddings in
ChromaDB, and answers questions using Google Gemini (free tier), with
citations back to the source document/page, multilingual support, and a
document-comparison ("contradiction check") endpoint.

**Stack:** FastAPI · Streamlit · ChromaDB · SentenceTransformers · PyMuPDF ·
Google Gemini API (free tier) · python-dotenv

---

## 1. Setup

### Prerequisites
- Python 3.10+
- A free Gemini API key from https://aistudio.google.com/apikey

### Install

```bash
git clone <this-repo>
cd rag-project
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your key>
```

### Add your documents

Place **at least 5 PDF files** into `data/pdfs/` (the directory referenced
by `PDF_DATA_DIR` in `.env`).

### Ingest documents

```bash
python scripts/ingest.py
```

This loads every PDF in `data/pdfs/`, chunks it, generates embeddings
locally (first run downloads the SentenceTransformers model, ~90MB), and
stores everything in a persistent Chroma database under `./chroma_db/`.

You can re-run this any time you add new PDFs — chunk IDs are stable, so
re-ingesting the same file safely upserts rather than duplicating.

### Run the API

```bash
uvicorn app.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive Swagger docs.

### Run the Streamlit UI

In a second terminal (with the API already running):

```bash
streamlit run streamlit_app/app.py
```

---

## 2. Architecture

```
┌─────────────────┐      ┌──────────────────────────────────────────┐
│  Streamlit UI    │ HTTP │              FastAPI backend             │
│ (streamlit_app/) │◄────►│                (app/main.py)             │
└─────────────────┘      └──────────────────────────────────────────┘
                                     │
                    ┌────────────────┼────────────────────┐
                    ▼                ▼                     ▼
          ┌──────────────┐ ┌──────────────────┐  ┌──────────────────┐
          │  Ingestion   │ │  Vector Store     │  │  LLM Layer        │
          │  pdf_loader  │ │  (ChromaDB,       │  │  gemini_client.py │
          │  chunker     │ │   persisted to    │  │  translator.py    │
          │  embedder    │ │   ./chroma_db)    │  │  (Gemini API)     │
          └──────────────┘ └──────────────────┘  └──────────────────┘
                    ▲                ▲                     ▲
                    └────────────────┴─────────────────────┘
                             services/qa_service.py
                          services/contradiction_service.py
```

**Request flow for `/ask`:**
1. Detect the question's language (`langdetect`).
2. Translate to English if needed (via Gemini) — retrieval and the
   underlying embeddings operate in English.
3. Embed the (English) question with SentenceTransformers.
4. Retrieve the top-k most similar chunks from ChromaDB (optionally
   filtered to a single source document).
5. Build a numbered context block from the retrieved chunks and ask Gemini
   to answer **strictly from that context**, emitting a specific sentinel
   if the context is insufficient.
6. Translate the answer back to the original query language.
7. Return the answer plus structured citations (filename, page, chunk ID,
   snippet, similarity score).

**Request flow for `/contradict`:**
1. Embed the given topic.
2. Retrieve top-k chunks filtered to `doc1`, and separately to `doc2`.
3. If either document has no relevant chunks, immediately return
   `insufficient_information` without calling the LLM.
4. Otherwise, send both labeled passage sets to Gemini and ask it to
   classify the relationship as `contradiction`, `agreement`,
   `insufficient_information`, or `unrelated`, with an explanation
   referencing specific passages.
5. Parse the structured `VERDICT:` / `EXPLANATION:` response. If the model
   doesn't follow the format, we fall back to `insufficient_information`
   rather than guessing.

### Folder structure

```
rag-project/
├── app/
│   ├── main.py                    # FastAPI app: /ask, /contradict, /ingest, /sources, /health
│   ├── config.py                  # Settings loaded from .env
│   ├── logging_config.py          # Console + rotating file logging
│   ├── models.py                  # Pydantic request/response schemas
│   ├── ingestion/
│   │   ├── pdf_loader.py          # PyMuPDF-based per-page text extraction
│   │   ├── chunker.py             # Paragraph-aware chunking with overlap
│   │   └── embedder.py            # SentenceTransformers embeddings
│   ├── vectorstore/
│   │   └── chroma_store.py        # ChromaDB persistence + query wrapper
│   ├── llm/
│   │   ├── gemini_client.py       # Gemini API wrapper
│   │   └── translator.py          # langdetect + Gemini-based translation
│   └── services/
│       ├── qa_service.py          # /ask pipeline
│       └── contradiction_service.py  # /contradict pipeline
├── streamlit_app/
│   └── app.py                     # 3-tab UI: Ask / Compare / Ingest
├── scripts/
│   └── ingest.py                  # CLI bulk ingestion
├── data/pdfs/                     # Put your PDF files here
├── requirements.txt
├── .env.example
└── README.md
```

---

## 3. Chunking strategy

Implemented in `app/ingestion/chunker.py`:

1. **Per-page, not per-document.** Each page's text is chunked
   independently. This guarantees every chunk maps to exactly one page
   number, which keeps citations simple and trustworthy — at the cost of
   occasionally splitting content that spans a page break.
2. **Paragraph-aware greedy merge.** Text is split into paragraphs (blank
   line boundaries, falling back to single newlines since PDF extraction
   often lacks blank lines). Paragraphs are greedily merged into chunks up
   to `CHUNK_SIZE_CHARS` (default 1200 characters) so related sentences
   stay together rather than being cut at arbitrary character counts.
3. **Graceful handling of oversized paragraphs.** If a single paragraph
   exceeds the chunk size (e.g. a dense legal clause), it's split by
   sentence boundary, and if a single sentence is *still* too long, by raw
   character count as a last resort.
4. **Overlap.** Consecutive chunks within the same page share
   `CHUNK_OVERLAP_CHARS` (default 200) characters of trailing context from
   the previous chunk, so information near a chunk boundary isn't lost to
   retrieval.

This is a character-based strategy rather than token-based. It's simpler
and dependency-free, but not exactly aligned with the embedding model's
tokenizer — see Limitations.

---

## 4. Design decisions

- **Own embeddings, not Chroma's built-in embedding function.** We compute
  embeddings explicitly via SentenceTransformers and pass vectors into
  Chroma. This guarantees ingestion and query time always use the exact
  same model, and makes it trivial to swap embedding models later.
- **English as the retrieval pivot language.** Rather than maintaining
  multilingual embeddings/indices, non-English queries are translated to
  English before retrieval, and answers are translated back. This is
  simple and works with an English-centric embedding model, at the cost of
  an extra LLM round-trip and dependency on translation quality.
- **Explicit "not available" sentinel.** The QA prompt instructs Gemini to
  emit a specific marker string when the retrieved context doesn't support
  an answer. The service layer detects this marker and swaps in a clean,
  consistent user-facing message — rather than trusting the model to phrase
  "I don't know" consistently, or trying to detect refusals via fuzzy
  string matching.
- **Contradiction verdicts are constrained to 4 categories** with a strict
  output format (`VERDICT:` / `EXPLANATION:`), parsed defensively. If
  parsing fails, we default to `insufficient_information` instead of
  guessing — a wrong "no relevant info" is safer than a wrong "they agree."
- **No relevance threshold on similarity score.** `/ask` and `/contradict`
  currently return the top-k nearest chunks regardless of how similar they
  actually are, then rely on the LLM to say "not available" if they're not
  actually relevant. **Review point:** for stricter behavior, you may want
  to add a distance/score cutoff in `chroma_store.py` before chunks are
  even sent to the LLM.
- **Chunk IDs double as idempotency keys.** IDs are deterministic
  (`filename::page_N::chunk_i`), so re-ingesting the same PDF upserts
  rather than duplicating — convenient during development, but it also
  means editing a PDF's content without renaming it can leave stale chunks
  if page/paragraph counts shrink. See Limitations.
- **CORS is wide open** (`allow_origins=["*"]`) for local-development
  convenience. **Review before any real deployment.**

---

## 5. Limitations

- **No OCR.** Scanned PDFs (image-only pages) will yield empty text for
  those pages; `pdf_loader.py` logs a warning but does not attempt OCR.
- **Character-based chunking**, not token-based — chunk sizes are only a
  rough proxy for the embedding model's actual token budget.
- **Translation quality depends on Gemini** and adds latency/cost (still
  free-tier, but consumes quota) for every non-English query.
  `langdetect` can also misclassify very short or ambiguous queries.
- **No authentication** on any endpoint — anyone who can reach the API can
  query, ingest, or list documents.
- **No automated relevance threshold** — irrelevant-but-nearest chunks are
  still passed to the LLM; the "not available" behavior depends entirely on
  the LLM correctly recognizing that context doesn't answer the question.
- **`/contradict` retrieves independently per document** using the same
  topic embedding — it does not verify that the two retrieved chunk sets
  are actually "about the same thing" before asking Gemini to compare them.
- **Single-collection design.** All documents share one Chroma collection,
  differentiated only by `source` metadata — fine for a handful of PDFs,
  but not designed for large-scale multi-tenant use.
- **`list_sources()` loads all metadata into memory** to deduplicate source
  filenames — acceptable at small scale, not for very large collections.
- **Free-tier Gemini rate limits** apply; heavy testing (e.g. rapid-fire
  `/ask` calls) can hit quota limits.

---

## 6. Future improvements

- Add a similarity-score threshold before context is sent to the LLM.
- Token-based chunking aligned to the embedding model's tokenizer.
- File upload support in `/ingest` (currently server-filesystem only).
- Basic API-key auth middleware for the FastAPI app.
- Reciprocal/keyword hybrid retrieval (e.g. BM25 + embeddings) for better
  recall on exact terms (names, numbers) that embeddings can miss.
- Batch/streaming responses for long answers.
- Automated tests (pytest) around chunking edge cases and the API contract.
- OCR fallback (e.g. Tesseract) for scanned PDFs.

---

## 7. Assumptions made

- You are running everything locally for learning/demo purposes, not
  deploying to production as-is.
- "Free tools" means: local/open-source components (ChromaDB,
  SentenceTransformers, PyMuPDF, langdetect) plus Gemini's free API tier —
  not that every tool is open-source (Gemini is a hosted, metered API).
- "Translation at the boundary" was implemented via Gemini itself rather
  than a separate translation API/library, to avoid adding another paid or
  unreliable dependency — see Design decisions.
- Citations use page number as the addressable unit (PyMuPDF gives
  reliable page-level text), plus a chunk ID for exact traceability within
  a page.
- `doc1`/`doc2` in `/contradict` are expected to be exact filenames as
  returned by `GET /sources` (i.e. what's actually stored in Chroma
  metadata) — not fuzzy-matched.

---

## 8. Places to review or customize before relying on this

- **`GEMINI_MODEL`** in `.env` — verify it's still a valid, available
  free-tier model name; Google occasionally renames/deprecates models.
- **`app/main.py` CORS config** — restrict `allow_origins` for anything
  beyond local use.
- **Similarity score interpretation** in `qa_service.py` /
  `contradiction_service.py` (`1 - distance`) — this is a rough,
  unvalidated proxy for relevance, not a calibrated confidence score.
- **Chunk size/overlap** (`CHUNK_SIZE_CHARS`, `CHUNK_OVERLAP_CHARS` in
  `.env`) — tune for your documents; dense technical PDFs may want smaller
  chunks, narrative documents larger ones.
- **`requirements.txt` version pins** — these were current when this
  project was written; relax (`==x.y.z` → nothing) if you hit resolver
  conflicts on your platform.
- **No authentication** — add before exposing this beyond localhost.
- **`/ingest` file-system assumption** — it reads from a server-side path,
  not an uploaded file; adjust if you need browser-based upload.

---

## API quick reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check + chunk count |
| `/ingest` | POST | Ingest all PDFs from a directory |
| `/sources` | GET | List distinct ingested filenames |
| `/ask` | POST | `{question, top_k?, source_filter?}` → grounded answer + citations |
| `/contradict` | POST | `{doc1, doc2, topic, top_k?}` → verdict + explanation + citations |

Full interactive documentation is available at `/docs` while the API is running.

## AI Use Log

- **Claude (Sonnet 5)** — Used to design 
  the full system architecture, generate all source code (FastAPI backend, 
  PDF ingestion pipeline, paragraph-aware chunking logic, ChromaDB vector 
  store integration, SentenceTransformers embedding layer, Gemini API client, 
  language detection/translation module, /ask and /contradict service logic, 
  Streamlit UI, CLI ingestion script), write and structure this README 
  (setup, architecture, chunking strategy, design decisions, limitations, 
  future improvements), and get step-by-step guidance on Git/GitHub 
  initialization, staged commits, and repository setup for submission.
