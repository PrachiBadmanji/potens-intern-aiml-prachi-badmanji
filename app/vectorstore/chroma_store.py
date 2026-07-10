"""ChromaDB persistence layer."""
import logging
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class ChromaStore:
    """Thin wrapper around a persistent ChromaDB collection.

    We compute embeddings ourselves (via SentenceTransformers, see
    ingestion/embedder.py) and pass them in explicitly rather than relying on
    Chroma's built-in embedding function. This guarantees the exact same
    model is used at ingestion time and query time.
    """

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")

        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
        )
        logger.info(
            "Upserted %d chunks into collection '%s'",
            len(chunks),
            settings.chroma_collection_name,
        )

    def query(
        self,
        query_embedding: List[float],
        top_k: int,
        source_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query the collection. Returns a list of result dicts with keys:
        chunk_id, source, page, text, distance.
        """
        where: Optional[Dict[str, Any]] = {"source": source_filter} if source_filter else None

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", -1),
                    "distance": distance,
                }
            )
        return hits

    def count(self) -> int:
        return self._collection.count()

    def list_sources(self) -> List[str]:
        """Return the distinct set of source filenames currently indexed.

        NOTE: Chroma has no native DISTINCT query, so this pulls all
        metadata and dedupes in Python. Fine at small/medium scale (the
        scope of this learning project); would need revisiting for a
        very large collection.
        """
        all_items = self._collection.get(include=["metadatas"])
        sources = {m["source"] for m in all_items.get("metadatas", []) if m.get("source")}
        return sorted(sources)


_store: Optional[ChromaStore] = None


def get_store() -> ChromaStore:
    """Singleton accessor so the FastAPI app (and any script) share one Chroma client."""
    global _store
    if _store is None:
        _store = ChromaStore()
    return _store
