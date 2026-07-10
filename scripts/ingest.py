"""Standalone CLI ingestion script.

Usage:
    python scripts/ingest.py --dir ./data/pdfs

Prefer this over the /ingest endpoint for the initial bulk load of your 5+
documents, since it prints clearer console progress for larger batches.
"""
import argparse
import logging
import sys
from pathlib import Path

# Allow running as `python scripts/ingest.py` from the project root without
# needing to install the project as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.ingestion.chunker import chunk_pages  # noqa: E402
from app.ingestion.embedder import embed_texts  # noqa: E402
from app.ingestion.pdf_loader import load_pdfs_from_dir  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.vectorstore.chroma_store import get_store  # noqa: E402

configure_logging()
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    parser.add_argument(
        "--dir",
        type=str,
        default=settings.pdf_data_dir,
        help="Directory containing PDF files (default: %(default)s)",
    )
    args = parser.parse_args()

    pdf_dir = Path(args.dir)
    logger.info("Loading PDFs from %s", pdf_dir)
    pages = load_pdfs_from_dir(pdf_dir)

    if not pages:
        logger.error(
            "No pages loaded - nothing to ingest. Check the directory path "
            "and that it actually contains .pdf files."
        )
        return

    chunks = chunk_pages(pages, settings.chunk_size_chars, settings.chunk_overlap_chars)
    logger.info("Created %d chunks. Generating embeddings...", len(chunks))

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    store = get_store()
    store.add_chunks(chunks, embeddings)

    sources = sorted({c.source for c in chunks})
    logger.info("Ingestion complete. Documents indexed: %s", sources)
    logger.info("Total chunks now in collection: %d", store.count())


if __name__ == "__main__":
    main()
