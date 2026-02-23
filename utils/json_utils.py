"""JSON parsing and validation utilities."""

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


def extract_json_block(text: str) -> str | None:
    """
    Extract a JSON object or array from text (handles markdown code blocks).

    Args:
        text: Raw string that may contain ```json ... ``` or raw JSON.

    Returns:
        Extracted JSON string or None if not found.
    """
    text = text.strip()
    # Try markdown code block first
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if match:
        return match.group(1).strip()
    # Try to find outermost { ... } or [ ... ]
    start_brace = text.find("{")
    start_bracket = text.find("[")
    if start_brace >= 0 and (start_bracket < 0 or start_brace < start_bracket):
        depth = 0
        for i in range(start_brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start_brace : i + 1]
    elif start_bracket >= 0:
        depth = 0
        for i in range(start_bracket, len(text)):
            if text[i] == "[":
                depth += 1
            elif text[i] == "]":
                depth -= 1
                if depth == 0:
                    return text[start_bracket : i + 1]
    return text if text.startswith("{") or text.startswith("[") else None


def parse_json_safe(raw: str) -> dict[str, Any] | None:
    """
    Parse JSON string with validation; returns None on failure.

    Args:
        raw: JSON string (may be wrapped in markdown).

    Returns:
        Parsed dict or None.
    """
    block = extract_json_block(raw)
    if block is None:
        return None
    try:
        return json.loads(block)
    except json.JSONDecodeError as e:
        logger.warning("JSON parse error: %s", e)
        return None
