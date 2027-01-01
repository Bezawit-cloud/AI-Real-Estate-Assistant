"""Deterministic lead-capture consent wording and response parsing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from app.llm.client import LLMMessage

ConsentDecision = Literal["granted", "denied"]

LEAD_CONSENT_REQUEST_WORDING = (
    "Would you like me to share your contact details with the agency so "
    "they can follow up?"
)

LEAD_CONSENT_REFUSAL_REPLY = (
    "Understood. I won't share or save your contact details."
)

_CONSENT_REFUSAL_STATEMENT = re.compile(
    r"\b(?:won't|will\s+not|can't|cannot|do\s+not|don't)\s+"
    r"(?:share|save|store|send|pass)\b",
    re.IGNORECASE,
)

_CONTACT_DETAILS = (
    r"(?:contact(?:\s+(?:details|info(?:rmation)?))?|"
    r"phone(?:\s+number)?|email(?:\s+address)?|your details)"
)

_CONSENT_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:would you like me to|may i|can i|could i|shall i|"
        r"do you want me to|is it (?:okay|all right) if i)\b"
        r".{0,80}\b(?:share|save|store|send|pass)\b"
        r".{0,80}\b" + _CONTACT_DETAILS + r"\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:do you|would you|are you willing to)\b"
        r".{0,80}\b(?:consent|agree|permission)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:consent|permission)\b.{0,120}\b"
        r"(?:contact|phone|email|details|save|store|share)\b",
        re.IGNORECASE,
    ),
)

_CONTACT_NOUN = (
    r"(?:contact\s+(?:details|info(?:rmation)?|number)|"
    r"phone(?:\s+number)?|email(?:\s+address)?|"
    r"your\s+(?:full\s+)?name)"
)

_CONTACT_REQUEST_PATTERNS = (
    re.compile(
        r"\b(?:what(?:'s|\s+is)|share|provide|give|send|tell|confirm)\b"
        r"[^.!?]{0,80}\b" + _CONTACT_NOUN + r"\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b" + _CONTACT_NOUN + r"\b[^.!?]{0,80}\b"
        r"(?:what(?:'s|\s+is)|share|provide|give|send|tell|confirm)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:may|can|could)\s+i\s+(?:have|get)\b[^.!?]{0,80}\b"
        + _CONTACT_NOUN
        + r"\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+need|i'll\s+need|we\s+need)\b[^.!?]{0,80}\b"
        + _CONTACT_NOUN
        + r"\b",
        re.IGNORECASE,
    ),
)

_NEGATIVE_PATTERNS = (
    re.compile(r"^(?:no|nope|nah|never|decline|refuse|stop)(?:\b|[,.!])", re.I),
    re.compile(
        r"\b(?:do\s+not|don't|dont|does\s+not|doesn't)\s+"
        r"(?:consent|agree|share|save|store|send|pass|want|need|wish)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:i\s+)?(?:decline|refuse|withdraw|revoke)\b",
        re.I,
    ),
    re.compile(r"\b(?:not\s+interested|not\s+now|rather\s+not)\b", re.I),
    re.compile(r"^(?:አይ|አይደለም)(?:\b|\s|$)", re.I),
)

_AFFIRMATIVE_PATTERNS = (
    re.compile(
        r"^(?:yes|yeah|yep|yup|sure|ok|okay|absolutely|definitely|"
        r"of\s+course|please|go\s+ahead)\b",
        re.I,
    ),
    re.compile(r"^(?:i\s+)?(?:agree|consent|confirm)\b", re.I),
    re.compile(r"\b(?:i\s+)?(?:agree|consent|confirm)\b", re.I),
    re.compile(
        r"\b(?:you\s+(?:can|may)|please)\s+(?:share|save|store|send)\b",
        re.I,
    ),
    re.compile(r"\b(?:share|save|store)\s+(?:my|them|it)\b", re.I),
    re.compile(r"^(?:አዎ|እሺ)(?:\b|\s|$)", re.I),
)


def is_lead_consent_request(text: str) -> bool:
    """Return whether assistant text asks permission to store/share contact."""
    normalized = " ".join(text.split())
    if not normalized:
        return False
    if LEAD_CONSENT_REQUEST_WORDING.lower() in normalized.lower():
        return True
    if _CONSENT_REFUSAL_STATEMENT.search(normalized) is not None:
        return False
    return any(
        pattern.search(normalized) is not None
        for pattern in _CONSENT_REQUEST_PATTERNS
    )


def is_contact_details_request(text: str) -> bool:
    """Return whether assistant text asks the customer for contact details."""
    normalized = " ".join(text.split())
    if not normalized:
        return False
    return any(
        pattern.search(normalized) is not None
        for pattern in _CONTACT_REQUEST_PATTERNS
    )


def pending_consent_wording(
    history: Sequence[object],
) -> str | None:
    """Return the last assistant message if it requested lead consent."""
    for message in reversed(history):
        if not isinstance(message, LLMMessage):
            continue
        if message.role == "user":
            return None
        if message.role == "assistant":
            if is_lead_consent_request(message.content):
                return message.content
            return None
    return None


def parse_consent_response(message: str) -> ConsentDecision | None:
    """Parse an explicit yes/no answer; ambiguous replies return ``None``."""
    normalized = " ".join(message.strip().split())
    if not normalized:
        return None

    if any(pattern.search(normalized) for pattern in _NEGATIVE_PATTERNS):
        return "denied"
    if any(pattern.search(normalized) for pattern in _AFFIRMATIVE_PATTERNS):
        return "granted"
    return None
