"""Configuration package."""

from config.settings import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_TIMEOUT_SECONDS,
    DATA_DIR,
    OPENAI_API_KEY,
    OPENAI_TIMEOUT_SECONDS,
    PROJECT_ROOT,
)

__all__ = [
    "DEEPGRAM_API_KEY",
    "DEEPGRAM_TIMEOUT_SECONDS",
    "OPENAI_API_KEY",
    "OPENAI_TIMEOUT_SECONDS",
    "PROJECT_ROOT",
    "DATA_DIR",
]
