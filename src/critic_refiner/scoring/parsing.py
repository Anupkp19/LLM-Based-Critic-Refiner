"""Robust JSON extraction from model output."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


class JSONExtractionError(ValueError):
    """The model reply did not contain a usable JSON object."""


def _balanced_objects(text: str):
    """Yield every top-level ``{...}`` span, respecting strings and escapes."""
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                yield text[start : i + 1]


def _loads(candidate: str) -> dict[str, Any] | None:
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        # Trailing commas are the most common slip; try once without them.
        try:
            value = json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def extract_json(text: str) -> dict[str, Any]:
    """Return the first JSON object in ``text``.

    Accepts bare JSON, fenced ```json blocks, and JSON surrounded by prose.
    """
    if not text or not text.strip():
        raise JSONExtractionError("empty reply")
    candidates = [text.strip()]
    candidates.extend(m.group(1).strip() for m in _FENCE_RE.finditer(text))
    for candidate in candidates:
        parsed = _loads(candidate)
        if parsed is not None:
            return parsed
    for span in _balanced_objects(text):
        parsed = _loads(span)
        if parsed is not None:
            return parsed
    raise JSONExtractionError("no JSON object found in reply")
