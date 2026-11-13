"""Best-effort redaction for trace text and persisted tool arguments."""

from __future__ import annotations

import re
from typing import Any

SENSITIVE_TOOL_ARGUMENTS = frozenset(
    {
        "name",
        "phone",
        "email",
        "customer_name",
        "note",
        "preferred_time_text",
    }
)

_EMAIL_PATTERN = re.compile(
    r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w-])"
)
_PHONE_CANDIDATE_PATTERN = re.compile(
    r"(?<![\w+])\+?\d[\d\s().-]{5,}\d(?![\w])"
)


def redact_text(value: str | None) -> str | None:
    """Redact obvious emails and phone-like numbers in free text.

    This is deliberately best-effort. It does not detect every possible phone
    format, names, addresses, or other personal information.
    """
    if value is None:
        return None

    text = _EMAIL_PATTERN.sub("[redacted-email]", value)

    def replace_phone(match: re.Match[str]) -> str:
        digits = sum(character.isdigit() for character in match.group(0))
        if 9 <= digits <= 15:
            return "[redacted-phone]"
        return match.group(0)

    return _PHONE_CANDIDATE_PATTERN.sub(replace_phone, text)


def redact_tool_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Return a recursively redacted copy of a tool argument dictionary."""
    redacted: dict[str, Any] = {}
    for key, value in arguments.items():
        if key in SENSITIVE_TOOL_ARGUMENTS:
            redacted[key] = "[redacted]"
        elif isinstance(value, dict):
            redacted[key] = redact_tool_arguments(value)
        elif isinstance(value, list):
            redacted[key] = [
                redact_tool_arguments(item)
                if isinstance(item, dict)
                else redact_text(item)
                if isinstance(item, str)
                else item
                for item in value
            ]
        elif isinstance(value, str):
            redacted[key] = redact_text(value)
        else:
            redacted[key] = value
    return redacted
