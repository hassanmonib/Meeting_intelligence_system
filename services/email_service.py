"""Follow-up email generation from structured extraction."""

import logging
from typing import Any

from services.llm_service import LLMService

logger = logging.getLogger(__name__)

EMAIL_SYSTEM_PROMPT = """You are a professional assistant writing meeting follow-up emails.
Generate a single email body (no subject line unless asked) based on the structured meeting data.
Write in the requested tone: formal, casual, or executive summary.
- Formal: professional, clear, suitable for clients or stakeholders.
- Casual: friendly, concise, suitable for internal teams.
- Executive summary: brief, bullet-style highlights and action items for leadership.
Output only the email body, no meta-commentary."""

EMAIL_USER_TEMPLATE = """Structured meeting data:
{json_data}

Tone: {tone}.

Generate the follow-up email body."""


class EmailService:
    """Generate follow-up emails from structured extraction."""

    def __init__(self, llm_service: LLMService | None = None) -> None:
        self._llm = llm_service or LLMService()

    def generate_email(
        self,
        structured_data: dict[str, Any],
        tone: str = "formal",
    ) -> str:
        """
        Generate a follow-up email from structured extraction.

        Args:
            structured_data: Dict with meeting_summary, decisions, action_items, risks, follow_up_questions.
            tone: One of "formal", "casual", "executive summary".

        Returns:
            Email body string.
        """
        import json
        tone = (tone or "formal").strip().lower()
        if tone not in ("formal", "casual", "executive summary"):
            tone = "formal"
        json_str = json.dumps(structured_data, indent=2)
        user_content = EMAIL_USER_TEMPLATE.format(json_data=json_str, tone=tone)
        try:
            return self._llm.chat(
                system_content=EMAIL_SYSTEM_PROMPT,
                user_content=user_content,
                temperature=0.3,
            )
        except Exception as e:
            logger.exception("Email generation failed: %s", e)
            raise
