"""Structured extraction from meeting transcript using LLM."""

import logging
from typing import Any

from models.schemas import StructuredExtraction
from services.llm_service import LLMService
from utils.json_utils import parse_json_safe

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a meeting analyst. Extract structured information from the given speaker-tagged transcript.
Output ONLY a single valid JSON object, no markdown or explanation. Use this exact schema:
{
  "meeting_summary": "string",
  "decisions": ["string"],
  "action_items": [
    {"task": "string", "assigned_to": "string", "deadline": "string"}
  ],
  "risks": ["string"],
  "follow_up_questions": ["string"]
}
Rules: meeting_summary must be a brief summary. decisions, risks, follow_up_questions are arrays of strings. action_items must have task, assigned_to, deadline (use empty string if unknown). Output nothing but the JSON."""

EXTRACTION_USER_TEMPLATE = """Transcript (speaker-tagged):
---
{transcript}
---
Extract the structured JSON as specified."""


class ExtractionService:
    """Extract structured insights from transcript using OpenAI."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self._llm = llm_service or LLMService()

    def _format_transcript(self, transcript: list[dict[str, str]]) -> str:
        """Format transcript list into readable text for the prompt."""
        lines = []
        for seg in transcript:
            speaker = seg.get("speaker", "Unknown")
            text = seg.get("text", "").strip()
            if text:
                lines.append(f"{speaker}: {text}")
        return "\n".join(lines) if lines else ""

    def extract(self, transcript: list[dict[str, str]], max_retries: int = 2) -> dict[str, Any]:
        """
        Extract structured data from transcript. Validates and normalizes to schema.

        Args:
            transcript: List of {"speaker": "...", "text": "..."}.
            max_retries: Retries on invalid JSON (schema enforcement retry).

        Returns:
            Dict matching StructuredExtraction schema (meeting_summary, decisions, action_items, risks, follow_up_questions).
        """
        text = self._format_transcript(transcript)
        if not text.strip():
            return self._empty_output()

        user_content = EXTRACTION_USER_TEMPLATE.format(transcript=text)
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                raw = self._llm.chat(
                    system_content=EXTRACTION_SYSTEM_PROMPT,
                    user_content=user_content,
                    temperature=0.0,
                )
                parsed = parse_json_safe(raw)
                if parsed is None:
                    raise ValueError("Invalid JSON in model output")
                structured = StructuredExtraction.from_dict(parsed)
                return structured.model_dump()
            except Exception as e:
                last_error = e
                logger.warning("Extraction attempt %s failed: %s", attempt + 1, e)
                if attempt < max_retries:
                    user_content = (
                        f"Previous output was invalid or did not match schema. Error: {e}. "
                        "Try again and output ONLY valid JSON with the exact schema."
                    )
                else:
                    break
        logger.error("Extraction failed after retries: %s", last_error)
        return self._empty_output()

    def _empty_output(self) -> dict[str, Any]:
        """Return schema-compliant empty extraction."""
        return {
            "meeting_summary": "",
            "decisions": [],
            "action_items": [],
            "risks": [],
            "follow_up_questions": [],
        }
