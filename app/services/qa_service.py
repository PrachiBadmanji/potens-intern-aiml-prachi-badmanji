"""Question-answering service: retrieval + grounded generation with citations."""
import logging
from typing import Any, Dict, List, Optional

from app.config import settings
from app.ingestion.embedder import embed_query
from app.llm.gemini_client import generate_text
from app.llm.translator import detect_language, translate_from_english, translate_to_english
from app.models import AskResponse, Citation
from app.vectorstore.chroma_store import get_store

logger = logging.getLogger(__name__)

# Sentinel the model is instructed to emit verbatim when the context does
# not support an answer. We detect it and swap in a clean, user-facing
# message rather than surfacing the raw marker.
_NOT_AVAILABLE_MARKER = "NOT_AVAILABLE_IN_DOCUMENTS"

_NOT_AVAILABLE_MESSAGE = (
    "The information needed to answer this question is not available in "
    "the ingested documents."
)

_SYSTEM_INSTRUCTION = (
    "You are a careful research assistant. You answer ONLY using the numbered "
    "context passages provided by the user. Rules:\n"
    "1. If the passages do not contain enough information to answer, respond "
    f"with exactly: {_NOT_AVAILABLE_MARKER}\n"
    "2. Never use outside knowledge, even if you are confident it is correct.\n"
    "3. Never fabricate facts, sources, or page numbers.\n"
    "4. When you do answer, be concise and refer to passages by their [N] "
    "number so the reader can see which passage supports which claim.\n"
    "5. Respond in English regardless of the language of the passages - "
    "translation back to the user's language happens outside of you."
)


def _build_context_block(hits: List[Dict[str, Any]]) -> str:
    lines = []
    for i, hit in enumerate(hits, start=1):
        lines.append(f"[{i}] (source: {hit['source']}, page: {hit['page']})\n{hit['text']}")
    return "\n\n".join(lines)


def _hit_to_citation(hit: Dict[str, Any]) -> Citation:
    # Chroma with cosine space returns a distance in [0, 2]; a simple
    # `1 - distance` gives a rough, human-readable "similarity" score.
    # REVIEW: treat this as a relative ranking signal, not a calibrated
    # probability - it has not been validated against ground truth.
    score = round(1 - hit["distance"], 4) if hit.get("distance") is not None else 0.0
    return Citation(
        source=hit["source"],
        page=hit["page"],
        chunk_id=hit["chunk_id"],
        snippet=hit["text"][:300],
        score=score,
    )


def answer_question(
    question: str, top_k: Optional[int] = None, source_filter: Optional[str] = None
) -> AskResponse:
    """Run the full RAG pipeline for a single question.

    Steps: detect language -> translate to English -> embed -> retrieve ->
    generate a grounded answer -> translate back -> attach citations.
    """
    top_k = top_k or settings.default_top_k

    query_language = detect_language(question)
    english_question = translate_to_english(question, query_language)
    logger.info("Question language detected as '%s'", query_language)

    query_embedding = embed_query(english_question)
    store = get_store()
    hits = store.query(query_embedding, top_k=top_k, source_filter=source_filter)

    if not hits:
        translated = translate_from_english(_NOT_AVAILABLE_MESSAGE, query_language)
        return AskResponse(
            question=question,
            answer=translated,
            answer_language=query_language,
            is_supported=False,
            citations=[],
        )

    context_block = _build_context_block(hits)
    prompt = (
        f"Context passages:\n\n{context_block}\n\n"
        f"Question: {english_question}\n\n"
        "Answer the question using only the passages above, following the "
        "rules in your instructions."
    )

    raw_answer = generate_text(prompt, system_instruction=_SYSTEM_INSTRUCTION)

    is_supported = _NOT_AVAILABLE_MARKER not in raw_answer
    english_answer = raw_answer if is_supported else _NOT_AVAILABLE_MESSAGE

    final_answer = translate_from_english(english_answer, query_language)
    citations = [_hit_to_citation(hit) for hit in hits] if is_supported else []

    return AskResponse(
        question=question,
        answer=final_answer,
        answer_language=query_language,
        is_supported=is_supported,
        citations=citations,
    )
