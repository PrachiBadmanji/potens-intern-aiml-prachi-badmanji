"""
Application configuration loaded from environment variables.

Copy `.env.example` to `.env` and fill in your own values before running
the application. See README.md for full setup instructions.
"""
import warnings
from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # --- Gemini ---
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    # REVIEW: model availability changes over time - verify this is still a
    # valid free-tier model at https://ai.google.dev/gemini-api/docs/models
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    # --- Embeddings ---
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # --- Chroma ---
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")

    # --- Chunking ---
    chunk_size_chars: int = int(os.getenv("CHUNK_SIZE_CHARS", "1200"))
    chunk_overlap_chars: int = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))

    # --- Retrieval ---
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "5"))

    # --- Data ---
    pdf_data_dir: str = os.getenv("PDF_DATA_DIR", "./data/pdfs")

    # --- API ---
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))

    # --- Logging ---
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_dir: str = os.getenv("LOG_DIR", "./logs")


settings = Settings()

# We warn rather than raise here so the module can still be imported (e.g.
# for tooling or tests) without a key configured. Endpoints that actually
# need Gemini will raise a clear error at call time (see llm/gemini_client.py).
if not settings.gemini_api_key:
    warnings.warn(
        "GEMINI_API_KEY is not set. Set it in your .env file before calling "
        "/ask or /contradict.",
        stacklevel=2,
    )

Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
Path(settings.log_dir).mkdir(parents=True, exist_ok=True)
Path(settings.pdf_data_dir).mkdir(parents=True, exist_ok=True)
