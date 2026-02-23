"""File handling utilities."""

import logging
import tempfile
from pathlib import Path
from typing import BinaryIO

logger = logging.getLogger(__name__)


def save_upload_to_temp(uploaded_file: BinaryIO, suffix: str = "") -> Path:
    """
    Save an uploaded file to a temporary location and return its path.

    Args:
        uploaded_file: File-like object (e.g. Streamlit UploadedFile).
        suffix: Optional suffix for the temp file (e.g. '.wav', '.mp3').

    Returns:
        Path to the saved temporary file.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        path = Path(tmp.name)
    logger.debug("Saved upload to %s", path)
    return path


def get_audio_suffix(filename: str) -> str:
    """Return a suitable suffix for the given audio filename."""
    p = Path(filename)
    ext = p.suffix.lower()
    if ext in (".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".mp4"):
        return ext
    return ".wav"
