"""Thin wrapper around the Google Gemini API (free tier).

Uses the `google-generativeai` SDK. All prompts used elsewhere in this
project instruct Gemini to answer strictly from provided context in order
to minimize hallucination - see services/qa_service.py and
services/contradiction_service.py for the actual prompts.
"""
import logging
from typing import Optional

import google.generativeai as genai

from app.config import settings

logger = logging.getLogger(__name__)

_configured = False


class GeminiError(Exception):
    """Raised when the Gemini API call fails or is misconfigured."""


def _ensure_configured() -> None:
    global _configured
    if _configured:
        return
    if not settings.gemini_api_key:
        raise GeminiError(
            "GEMINI_API_KEY is not set. Add it to your .env file. "
            "Get a free key at https://aistudio.google.com/apikey"
        )
    genai.configure(api_key=settings.gemini_api_key)
    _configured = True


def generate_text(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Call Gemini and return the plain text response.

    Args:
        prompt: The user/content prompt.
        system_instruction: Optional system-level instruction.
        temperature: Sampling temperature (kept low by default since this
            project favors factual, grounded answers over creativity).

    Raises:
        GeminiError: On any failure to reach the API or on an empty/blocked
            response.
    """
    _ensure_configured()

    try:
        model = genai.GenerativeModel(
            model_name=settings.gemini_model,
            system_instruction=system_instruction,
        )
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(temperature=temperature),
        )
    except Exception as exc:
        logger.exception("Gemini API call failed")
        raise GeminiError(f"Gemini API call failed: {exc}") from exc

    text = getattr(response, "text", None)
    if not text:
        # This can happen if the response was blocked by safety filters, or
        # if the model returned only non-text content.
        logger.error("Gemini returned an empty response: %s", response)
        raise GeminiError(
            "Gemini returned an empty response (it may have been blocked by "
            "safety filters, or the free-tier quota may be exhausted)."
        )

    return text.strip()
