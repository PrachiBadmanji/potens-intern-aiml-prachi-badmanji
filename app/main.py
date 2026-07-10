"""FastAPI application entrypoint.

Run with:
    uvicorn app.main:app --reload --port 8000

Or:
    python -m app.main
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import embed_texts
from app.ingestion.pdf_loader import PDFLoadError, load_pdfs_from_dir
from app.llm.gemini_client import GeminiError
from app.logging_config import configure_logging
from app.models import (
    AskRequest,
    AskResponse,
    ContradictRequest,
    ContradictResponse,
    HealthResponse,
    IngestResponse,
)
from app.services.contradiction_service import compare_documents
from app.services.qa_service import answer_question
from app.vectorstore.chroma_store import get_store

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG API. Chroma persist dir: %s", settings.chroma_persist_dir)
    if not settings.gemini_api_key:
        logger.warning(
            "GEMINI_API_KEY is not set - /ask and /contradict will fail until "
            "it is configured in .env"
        )
    yield
    logger.info("Shutting down RAG API.")


app = FastAPI(
    title="RAG Learning Project",
    description="A minimal, production-shaped Retrieval-Augmented Generation "
    "API built for learning purposes.",
    version="0.1.0",
    lifespan=lifespan,
)

# NOTE (REVIEW): CORS is wide open here for local development convenience.
# Restrict `allow_origins` before deploying this anywhere beyond localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store = get_store()
    return HealthResponse(status="ok", collection_count=store.count())


@app.post("/ingest", response_model=IngestResponse)
def ingest(directory: Optional[str] = None) -> IngestResponse:
    """Ingest all PDFs from a directory (default: settings.pdf_data_dir).

    Exposed as an endpoint for convenience during development / from the
    Streamlit UI. For a one-off bulk ingest with clearer console progress,
    prefer running `scripts/ingest.py` directly instead.
    """
    pdf_dir = Path(directory) if directory else Path(settings.pdf_data_dir)
    if not pdf_dir.exists():
        raise HTTPException(status_code=400, detail=f"Directory not found: {pdf_dir}")

    try:
        pages = load_pdfs_from_dir(pdf_dir)
    except PDFLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not pages:
        return IngestResponse(files_processed=[], total_chunks=0, skipped_files=[])

    chunks = chunk_pages(pages, settings.chunk_size_chars, settings.chunk_overlap_chars)
    if not chunks:
        return IngestResponse(files_processed=[], total_chunks=0, skipped_files=[])

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    store = get_store()
    store.add_chunks(chunks, embeddings)

    processed_files: List[str] = sorted({c.source for c in chunks})
    return IngestResponse(
        files_processed=processed_files, total_chunks=len(chunks), skipped_files=[]
    )


@app.get("/sources", response_model=List[str])
def list_sources() -> List[str]:
    """List distinct source filenames currently indexed in the vector store.

    Use these exact filenames as `doc1`/`doc2` in /contradict, and as
    `source_filter` in /ask.
    """
    return get_store().list_sources()


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        return answer_question(
            question=request.question,
            top_k=request.top_k,
            source_filter=request.source_filter,
        )
    except GeminiError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - safety net for unexpected errors
        logger.exception("Unexpected error in /ask")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc


@app.post("/contradict", response_model=ContradictResponse)
def contradict(request: ContradictRequest) -> ContradictResponse:
    try:
        return compare_documents(
            doc1=request.doc1,
            doc2=request.doc2,
            topic=request.topic,
            top_k=request.top_k,
        )
    except GeminiError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - safety net for unexpected errors
        logger.exception("Unexpected error in /contradict")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.api_host, port=settings.api_port, reload=True)
