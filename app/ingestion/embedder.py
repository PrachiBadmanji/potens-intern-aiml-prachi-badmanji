"""Embedding generation using SentenceTransformers (local, free, offline)."""
import logging
from functools import lru_cache
from typing import List

from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load (and cache) the SentenceTransformer model.

    Cached with lru_cache so the relatively expensive model load happens
    only once per process, and is shared across ingestion and query calls.
    """
    logger.info("Loading embedding model: %s", settings.embedding_model_name)
    return SentenceTransformer(settings.embedding_model_name)


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts. Returns one embedding vector per input text."""
    if not texts:
        return []
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()


def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    return embed_texts([query])[0]
