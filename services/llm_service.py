"""LLM service wrapper for OpenAI API."""

import logging
from typing import Any

from config import OPENAI_API_KEY, OPENAI_TIMEOUT_SECONDS
from openai import OpenAI

logger = logging.getLogger(__name__)


class LLMService:
    """OpenAI chat completion wrapper."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: int | None = None,
        model: str = "gpt-4o-mini",
    ) -> None:
        self._api_key = api_key or OPENAI_API_KEY
        self._timeout = timeout_seconds if timeout_seconds is not None else OPENAI_TIMEOUT_SECONDS
        self._model = model
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            if not self._api_key:
                raise ValueError("OPENAI_API_KEY is not set")
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def chat(
        self,
        system_content: str,
        user_content: str,
        temperature: float = 0.0,
    ) -> str:
        """
        Single completion with system + user messages.

        Args:
            system_content: System message (deterministic instructions).
            user_content: User message (e.g. transcript).
            temperature: 0 for deterministic output.

        Returns:
            Assistant message content.
        """
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                ],
                temperature=temperature,
                timeout=float(self._timeout),
            )
        except Exception as e:
            logger.exception("OpenAI API error: %s", e)
            raise
        msg = response.choices[0].message if response.choices else None
        return (msg.content or "").strip()
