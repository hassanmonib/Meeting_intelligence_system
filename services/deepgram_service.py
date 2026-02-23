"""Deepgram transcription service with speaker diarization."""

import logging
from pathlib import Path
from typing import Any

from config import DEEPGRAM_API_KEY, DEEPGRAM_TIMEOUT_SECONDS
from deepgram import DeepgramClient

logger = logging.getLogger(__name__)


class DeepgramService:
    """Transcribe audio using Deepgram with diarization."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self._api_key = api_key or DEEPGRAM_API_KEY
        self._timeout = timeout_seconds if timeout_seconds is not None else DEEPGRAM_TIMEOUT_SECONDS
        self._client: DeepgramClient | None = None

    def _get_client(self) -> DeepgramClient:
        if self._client is None:
            if not self._api_key:
                raise ValueError("DEEPGRAM_API_KEY is not set")
            self._client = DeepgramClient(api_key=self._api_key)
        return self._client

    def transcribe(self, file_path: str) -> list[dict[str, str]]:
        """
        Transcribe audio file with speaker diarization.

        Args:
            file_path: Path to audio file (local path).

        Returns:
            List of {"speaker": "Speaker N", "text": "..."} in order.

        Raises:
            ValueError: If API key is missing or file invalid.
            Exception: On API/timeout errors (logged).
        """
        path = Path(file_path)
        if not path.is_file():
            raise ValueError(f"Audio file not found: {file_path}")

        client = self._get_client()
        with open(path, "rb") as f:
            audio_bytes = f.read()

        request_options = {"timeout_in_seconds": self._timeout}
        try:
            response = client.listen.v1.media.transcribe_file(
                request=audio_bytes,
                model="nova-2",
                diarize=True,
                smart_format=True,
                punctuate=True,
                utterances=True,
                request_options=request_options,
            )
        except Exception as e:
            logger.exception("Deepgram API error: %s", e)
            raise

        return self._response_to_segments(response)

    def _to_dict(self, obj: Any) -> dict[str, Any]:
        """Normalize SDK response to dict (support both dict and object)."""
        if isinstance(obj, dict):
            return obj
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        return {}

    def _response_to_segments(self, response: Any) -> list[dict[str, str]]:
        """Convert Deepgram response to list of speaker-tagged segments."""
        segments: list[dict[str, str]] = []
        data = self._to_dict(response)
        results = data.get("results") or {}
        res_dict = self._to_dict(results)
        channels = res_dict.get("channels") or []
        alternatives = []
        if channels:
            ch0 = channels[0]
            ch0_dict = self._to_dict(ch0) if not isinstance(ch0, dict) else ch0
            alternatives = ch0_dict.get("alternatives") or []
        utterances = res_dict.get("utterances") or []

        if utterances:
            for u in utterances:
                uu = self._to_dict(u)
                speaker = uu.get("speaker", 0)
                text = (uu.get("transcript") or "").strip()
                if text:
                    segments.append({"speaker": f"Speaker {speaker + 1}", "text": text})
            return segments

        words: list[Any] = []
        if alternatives:
            alt = alternatives[0]
            alt_dict = self._to_dict(alt) if not isinstance(alt, dict) else alt
            words = alt_dict.get("words") or []

        current_speaker: int | None = None
        current_text: list[str] = []
        for w in words:
            ww = self._to_dict(w) if not isinstance(w, dict) else w
            sp = ww.get("speaker", 0)
            word = (ww.get("word") or "").strip()
            if not word:
                continue
            if current_speaker is not None and sp != current_speaker and current_text:
                segments.append({
                    "speaker": f"Speaker {current_speaker + 1}",
                    "text": " ".join(current_text),
                })
                current_text = []
            current_speaker = sp
            current_text.append(word)
        if current_speaker is not None and current_text:
            segments.append({
                "speaker": f"Speaker {current_speaker + 1}",
                "text": " ".join(current_text),
            })
        return segments
