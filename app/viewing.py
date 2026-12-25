"""Deterministic viewing-request wording and response safety checks."""

from __future__ import annotations

import re

VIEWING_REQUEST_SUBMITTED_REPLY = (
    "Your viewing request has been submitted. The agency will contact you "
    "to confirm."
)

VIEWING_UNCONFIRMED_REPLY = (
    "I can't confirm a viewing. Viewing requests must be submitted to the "
    "agency for confirmation."
)

_VIEWING_CONFIRMED_PATTERNS = (
    re.compile(
        r"\b(?:viewing|visit|appointment)\b.{0,80}\b"
        r"(?:is|are|has\s+been|have\s+been|was|were|got)\s+"
        r"(?:now\s+)?(?:confirmed|scheduled|booked|approved|secured)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:confirmed|scheduled|booked|approved|secured)\b.{0,50}\b"
        r"(?:viewing|visit|appointment)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i(?:'ve|\s+have)?|we(?:'ve|\s+have)?)\s+"
        r"(?:confirmed|scheduled|booked|approved)\b",
        re.IGNORECASE,
    ),
)

_VIEWING_SUBMITTED_PATTERNS = (
    re.compile(
        r"\b(?:viewing|visit|appointment)\b.{0,70}\b"
        r"(?:is|are|has\s+been|have\s+been|was|were)\s+"
        r"(?:successfully\s+)?(?:submitted|recorded|created|sent|received)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:submitted|recorded|created)\s+(?:your|the)\s+"
        r"(?:viewing|visit|appointment)(?:\s+request)?\b",
        re.IGNORECASE,
    ),
)

_VIEWING_REQUEST_SAFE_CONTEXT = re.compile(
    r"\b(?:submitted|recorded|created)\b",
    re.IGNORECASE,
)


def claims_viewing_confirmed(text: str) -> bool:
    """Return whether text claims a viewing is confirmed or booked."""
    normalized = " ".join(text.split())
    if not normalized:
        return False
    return any(pattern.search(normalized) for pattern in _VIEWING_CONFIRMED_PATTERNS)


def claims_viewing_submitted(text: str) -> bool:
    """Return whether text claims a viewing request was already submitted."""
    normalized = " ".join(text.split())
    if not normalized:
        return False
    if VIEWING_REQUEST_SUBMITTED_REPLY.lower() in normalized.lower():
        return True
    return any(pattern.search(normalized) for pattern in _VIEWING_SUBMITTED_PATTERNS)
