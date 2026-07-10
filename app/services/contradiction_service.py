"""Contradiction/comparison service: compares two documents on a given topic."""
import logging
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.ingestion.embedder import embed_query
from app.llm.gemini_client import generate_text
from app.models import Citation, ContradictResponse
from app.vectorstore.chroma_store import get_store

logger = logging.getLogger(__name__)

_VALID_VERDICTS = {"contradiction", "agreement", "insufficient_information", "unrelated"}

_SYSTEM_INSTRUCTION = (
    "You are a careful research assistant comparing two sets of passages, "
    "each from a different document, on a specific topic. Rules:\n"
    "1. Base your analysis ONLY on the passages provided. Never use outside "
    "knowledge.\n"
    "2. Decide on exactly one verdict from this list: contradiction, "
    "agreement, insufficient_information, unrelated.\n"
    "   - 'insufficient_information': one or both documents have no "
    "relevant passages on the topic.\n"
    "   - 'unrelated': both documents have relevant-looking content but it "
    "does not actually overlap enough to compare meaningfully.\n"
    "3. Your response MUST follow this exact format:\n"
    "VERDICT: <one of the four words above>\n"
    "EXPLANATION: <2-5 sentences, referencing passages as [Doc1-N] / [Doc2-N]>\n"
    "4. Never fabricate facts, sources, or page numbers."
)


def _build_labeled_block(hits: List[Dict[str, Any]], label: str) -> str:
    if not hits:
        return f"({label}: no relevant passages found)"
    lines = []
    for i, hit in enumerate(hits, start=1):
        lines.append(f"[{label}-{i}] (source: {hit['source']}, page: {hit['page']})\n{hit['text']}")
    return "\n\n".join(lines)


def _hits_to_citations(hits: List[Dict[str, Any]]) -> List[Citation]:
    citations = []
    for hit in hits:
        score = round(1 - hit["distance"], 4) if hit.get("distance") is not None else 0.0
        citations.append(
            Citation(
                source=hit["source"],
                page=hit["page"],
                chunk_id=hit["chunk_id"],
                snippet=hit["text"][:300],
                score=score,
            )
        )
    return citations


def _parse_llm_output(raw: str) -> Tuple[str, str]:
    """Parse the VERDICT / EXPLANATION formatted response.

    Falls back to 'insufficient_information' with the raw text as the
    explanation if the model didn't follow the expected format, rather than
    guessing at a verdict we can't actually support.
    """
    verdict = "insufficient_information"
    explanation = raw.strip()

    for line in raw.splitlines():
        line = line.strip()
        if line.upper().startswith("VERDICT:"):
            candidate = line.split(":", 1)[1].strip().lower()
            if candidate in _VALID_VERDICTS:
                verdict = candidate
        elif line.upper().startswith("EXPLANATION:"):
            explanation = line.split(":", 1)[1].strip()

    return verdict, explanation


def compare_documents(
    doc1: str, doc2: str, topic: str, top_k: Optional[int] = None
) -> ContradictResponse:
    """Retrieve topic-relevant passages from two documents and ask Gemini to
    assess whether they agree, conflict, or lack sufficient information.

    NOTE: `doc1`/`doc2` must exactly match the `source` filename stored in
    the vector store (see GET /sources for the list of ingested filenames).
    """
    top_k = top_k or settings.default_top_k

    query_embedding = embed_query(topic)
    store = get_store()

    hits1 = store.query(query_embedding, top_k=top_k, source_filter=doc1)
    hits2 = store.query(query_embedding, top_k=top_k, source_filter=doc2)

    if not hits1 or not hits2:
        missing = [d for d, h in [(doc1, hits1), (doc2, hits2)] if not h]
        explanation = (
            "Not enough information was found in "
            + " and ".join(missing)
            + f" regarding the topic '{topic}' to perform a comparison. "
            "Confirm the document has been ingested (see GET /sources) and "
            "that the topic wording is likely to match its content."
        )
        return ContradictResponse(
            doc1=doc1,
            doc2=doc2,
            topic=topic,
            verdict="insufficient_information",
            explanation=explanation,
            doc1_citations=_hits_to_citations(hits1),
            doc2_citations=_hits_to_citations(hits2),
        )

    block1 = _build_labeled_block(hits1, "Doc1")
    block2 = _build_labeled_block(hits2, "Doc2")

    prompt = (
        f"Topic: {topic}\n\n"
        f"Document 1 passages ({doc1}):\n{block1}\n\n"
        f"Document 2 passages ({doc2}):\n{block2}\n\n"
        "Compare how these two documents address the topic above."
    )

    raw = generate_text(prompt, system_instruction=_SYSTEM_INSTRUCTION)
    verdict, explanation = _parse_llm_output(raw)

    return ContradictResponse(
        doc1=doc1,
        doc2=doc2,
        topic=topic,
        verdict=verdict,
        explanation=explanation,
        doc1_citations=_hits_to_citations(hits1),
        doc2_citations=_hits_to_citations(hits2),
    )
