"""PDF loading utilities built on PyMuPDF (fitz)."""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    filename: str
    page_number: int  # 1-indexed
    text: str


class PDFLoadError(Exception):
    """Raised when a PDF cannot be opened or read."""


def load_pdf_pages(pdf_path: Path) -> List[PageContent]:
    """Extract text per page from a single PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of PageContent, one per page, in page order. Pages with no
        extractable text (e.g. scanned images without OCR) are still
        returned with empty text so callers can decide how to handle them.

    Raises:
        PDFLoadError: If the file cannot be opened as a PDF.
    """
    if not pdf_path.exists():
        raise PDFLoadError(f"File not found: {pdf_path}")

    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:  # PyMuPDF raises generic exceptions on bad files
        raise PDFLoadError(f"Could not open '{pdf_path.name}' as a PDF: {exc}") from exc

    pages: List[PageContent] = []
    try:
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            text = page.get_text("text") or ""
            pages.append(
                PageContent(
                    filename=pdf_path.name,
                    page_number=page_index + 1,
                    text=text.strip(),
                )
            )
    finally:
        doc.close()

    empty_pages = sum(1 for p in pages if not p.text)
    if empty_pages:
        logger.warning(
            "%s: %d of %d pages had no extractable text (likely scanned "
            "images without OCR). This project does NOT perform OCR - "
            "see README limitations.",
            pdf_path.name,
            empty_pages,
            len(pages),
        )

    return pages


def load_pdfs_from_dir(directory: Path) -> List[PageContent]:
    """Load all PDFs in a directory. Returns combined page content across files.

    Files that fail to load are logged and skipped rather than aborting the
    whole batch - this keeps ingestion resilient to a single corrupt file.
    """
    directory = Path(directory)
    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found in %s", directory)

    all_pages: List[PageContent] = []
    for pdf_path in pdf_files:
        try:
            pages = load_pdf_pages(pdf_path)
            all_pages.extend(pages)
            logger.info("Loaded %s (%d pages)", pdf_path.name, len(pages))
        except PDFLoadError as exc:
            logger.error("Skipping file due to load error: %s", exc)

    return all_pages
