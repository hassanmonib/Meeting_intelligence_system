"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_env_path)


def get_env(key: str, default: str | None = None) -> str | None:
    """Get environment variable value."""
    return os.environ.get(key, default)


# API keys (never hardcode; always from env)
DEEPGRAM_API_KEY: str | None = get_env("DEEPGRAM_API_KEY")
OPENAI_API_KEY: str | None = get_env("OPENAI_API_KEY")

# Optional timeouts and limits
DEEPGRAM_TIMEOUT_SECONDS: int = int(get_env("DEEPGRAM_TIMEOUT_SECONDS", "300") or "300")
OPENAI_TIMEOUT_SECONDS: int = int(get_env("OPENAI_TIMEOUT_SECONDS", "60") or "60")

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data" / "sample_audio"
