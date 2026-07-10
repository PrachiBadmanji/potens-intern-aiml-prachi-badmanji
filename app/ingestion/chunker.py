"""Text chunking strategy.

Strategy (see README "Chunking strategy" for full rationale):
1. Split each page's text into paragraphs (blank-line separated, falling
   back to single-newline separated if no blank lines are present, which
   is common in PDF text extraction).
2. Greedily merge paragraphs into chunks up to `chunk_size_chars`.
3. If a single paragraph exceeds `chunk_size_chars`, hard-split it by
   sentence boundaries, then by raw characters as a last resort.
4. Apply a character-based overlap between consecutive chunks *within the
   same page* so context near chunk boundaries isn't lost.

Chunking is done per-page (chunks never span two pages). This is a
deliberate trade-off: it means every chunk maps to exactly one page number,
which keeps citations simple and trustworthy, at the cost of occasionally
splitting a sentence/paragraph that straddles a page break. See README for
discussion.
"""
import logging
import re
from dataclasses import dataclass
from typing import List

from app.ingestion.pdf_loader import PageContent

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: int
    text: str


def _split_into_paragraphs(text: str) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs and text.strip():
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    return paragraphs


def _hard_split(text: str, max_len: int) -> List[str]:
    """Split an oversized paragraph by sentence, then by raw characters."""
    sentences = _SENTENCE_SPLIT_RE.split(text)
    pieces: List[str] = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= max_len:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                pieces.append(current)
            if len(sentence) > max_len:
                for i in range(0, len(sentence), max_len):
                    pieces.append(sentence[i : i + max_len])
                current = ""
            else:
                current = sentence
    if current:
        pieces.append(current)
    return pieces


def chunk_page(page: PageContent, chunk_size_chars: int, chunk_overlap_chars: int) -> List[str]:
    """Chunk a single page's text into a list of chunk strings (with overlap applied)."""
    if not page.text:
        return []

    paragraphs = _split_into_paragraphs(page.text)
    raw_chunks: List[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para

        if len(candidate) <= chunk_size_chars:
            current = candidate
            continue

        if current:
            raw_chunks.append(current)
            current = ""

        if len(para) > chunk_size_chars:
            raw_chunks.extend(_hard_split(para, chunk_size_chars))
        else:
            current = para

    if current:
        raw_chunks.append(current)

    if chunk_overlap_chars <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    overlapped: List[str] = []
    for i, chunk_text in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(chunk_text)
            continue
        prev_tail = raw_chunks[i - 1][-chunk_overlap_chars:]
        overlapped.append(f"{prev_tail}\n...\n{chunk_text}")

    return overlapped


def chunk_pages(
    pages: List[PageContent],
    chunk_size_chars: int = 1200,
    chunk_overlap_chars: int = 200,
) -> List[Chunk]:
    """Chunk a list of pages (possibly spanning multiple documents) into Chunks
    with stable, human-readable chunk IDs of the form:

        <filename>::page_<N>::chunk_<i>
    """
    all_chunks: List[Chunk] = []
    for page in pages:
        page_chunks = chunk_page(page, chunk_size_chars, chunk_overlap_chars)
        for i, text in enumerate(page_chunks):
            chunk_id = f"{page.filename}::page_{page.page_number}::chunk_{i}"
            all_chunks.append(
                Chunk(chunk_id=chunk_id, source=page.filename, page=page.page_number, text=text)
            )

    logger.info("Produced %d chunks from %d pages", len(all_chunks), len(pages))
    return all_chunks
