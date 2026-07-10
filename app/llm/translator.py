"""Language detection + translation at the system boundary.

Design (see README "Design decisions" for the full rationale): we detect the
query's language locally and for free with `langdetect`, and - if it isn't
English - use Gemini itself to translate to and from English. This keeps
the retrieval/embedding pipeline operating in a single language while still
letting users ask questions in their own language.

This is a pragmatic "good enough for learning" approach, not a robust
translation pipeline - see README limitations for the trade-offs (e.g.
langdetect can misfire on very short queries).
"""
import logging

from langdetect import LangDetectException, detect

from app.llm.gemini_client import generate_text

logger = logging.getLogger(__name__)

ENGLISH = "en"


def detect_language(text: str) -> str:
    """Best-effort language detection. Falls back to English on failure."""
    try:
        return detect(text)
    except LangDetectException:
        logger.warning("Language detection failed for query; assuming English.")
        return ENGLISH


def translate_to_english(text: str, source_language: str) -> str:
    """Translate arbitrary text to English using Gemini."""
    if source_language == ENGLISH:
        return text
    prompt = (
        "Translate the following text to English. "
        "Return ONLY the translation, with no explanation or preamble.\n\n"
        f"Text:\n{text}"
    )
    return generate_text(prompt, temperature=0.0)


def translate_from_english(text: str, target_language: str) -> str:
    """Translate English text into the target language using Gemini."""
    if target_language == ENGLISH:
        return text
    prompt = (
        f"Translate the following text from English into the language with "
        f"ISO 639-1 code '{target_language}'. Preserve meaning and tone. "
        "Return ONLY the translation, with no explanation or preamble.\n\n"
        f"Text:\n{text}"
    )
    return generate_text(prompt, temperature=0.0)
