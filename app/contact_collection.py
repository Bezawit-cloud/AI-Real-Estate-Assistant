"""Deterministic contact-detail validation, extraction, and collection wording.

The model can converse naturally, but contact requests are normalized in
Python so the customer is asked for the phone number and full name together
in one short message, only for details that are still missing, and never
asked again for details already provided in the conversation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.consent import is_contact_details_request, is_lead_consent_request
from app.llm.client import LLMHistoryMessage, LLMMessage

CONTACT_REQUEST_PHONE_AND_NAME = (
    "What's your phone number and full name so the agency can follow up?"
)
CONTACT_REQUEST_PHONE = (
    "What's your phone number so the agency can follow up?"
)
CONTACT_REQUEST_FULL_NAME = (
    "What's your full name so the agency can follow up?"
)
CONTACT_DETAILS_ALREADY_KNOWN = (
    "I already have your phone number and full name."
)

_PHONE_PATTERN = re.compile(r"^\+?[0-9()\-\s]{5,30}$")
_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_PHONE_CANDIDATE_PATTERN = re.compile(
    r"(?<![\w+])\+?\d[\d\s().-]{4,30}\d(?![\w])"
)
_EMAIL_CANDIDATE_PATTERN = re.compile(
    r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w-])"
)
_PHONE_CONTEXT_NOISE = re.compile(
    r"\b(?:etb|birr|ብር|budget|price|cost|rent|rental|month|year|sqm|"
    r"square|met(?:er|re)s?|bed|beds|bedroom|bedrooms|bath|baths|"
    r"bathroom|bathrooms|property|listing|id)\b",
    re.IGNORECASE,
)
_LABELED_PHONE_PATTERN = re.compile(
    r"\b(?:phone(?:\s+number)?|mobile|tel(?:ephone)?|"
    r"call\s+me(?:\s+at)?|reach\s+me\s+at)\b"
    r"\s*(?:is|at|:|=)?\s*(?P<value>\+?[0-9A-Za-z][^\s,;]{1,40})",
    re.IGNORECASE,
)
_LABELED_EMAIL_PATTERN = re.compile(
    r"\b(?:e-?mail(?:\s+address)?)\b\s*(?:is|:|=)?\s*"
    r"(?P<value>[^\s,;]+)",
    re.IGNORECASE,
)
_LABELED_NAME_PATTERNS = (
    re.compile(
        r"\bmy\s+(?:full\s+)?name\s+(?:is|:|=)\s*"
        r"(?P<name>[^\W\d_][\w'’-]*(?:\s+[^\W\d_][\w'’-]*){0,4})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:full\s+name|name)\s*[:=]\s*"
        r"(?P<name>[^\W\d_][\w'’-]*(?:\s+[^\W\d_][\w'’-]*){0,4})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcall\s+me\s+(?P<name>[^\W\d_][\w'’-]*"
        r"(?:\s+[^\W\d_][\w'’-]*){0,3})",
        re.IGNORECASE,
    ),
)
_INTRO_NAME_PATTERN = re.compile(
    r"\b(?:i\s+am|i'm)\s+(?P<name>[^\W\d_][\w'’-]*"
    r"(?:\s+[^\W\d_][\w'’-]*){0,3})",
    re.IGNORECASE,
)

_NAME_CUT_WORDS = re.compile(
    r"\b(?:and|my|phone|number|email|e-mail|please|thanks|here|from|at|"
    r"in|on|looking|trying|interested|ready|sorry|not|just|currently|"
    r"still|save|contact|details|call|full|name|is|share|provide)\b",
    re.IGNORECASE,
)
_NAME_TOKEN_PATTERN = re.compile(
    r"^[^\W\d_](?:[^\W\d_]|['’-])*"
    r"(?:\s+[^\W\d_](?:[^\W\d_]|['’-])*){0,5}$",
    re.UNICODE,
)
_DATE_LIKE_PATTERN = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})$"
)
_FALLBACK_NAME_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "apartment",
        "apartments",
        "area",
        "at",
        "below",
        "budget",
        "buy",
        "buying",
        "call",
        "can",
        "commercial",
        "contact",
        "details",
        "e",
        "email",
        "etb",
        "find",
        "flat",
        "for",
        "from",
        "full",
        "furnished",
        "here",
        "home",
        "house",
        "i",
        "im",
        "in",
        "is",
        "it",
        "its",
        "land",
        "looking",
        "mail",
        "max",
        "me",
        "min",
        "my",
        "name",
        "need",
        "number",
        "office",
        "on",
        "or",
        "please",
        "phone",
        "reach",
        "rent",
        "rental",
        "renting",
        "save",
        "search",
        "searching",
        "share",
        "thanks",
        "the",
        "this",
        "to",
        "under",
        "use",
        "want",
        "with",
    }
)


def is_valid_phone(value: str | None) -> bool:
    if value is None:
        return False
    cleaned = value.strip()
    if not _PHONE_PATTERN.fullmatch(cleaned):
        return False
    if _DATE_LIKE_PATTERN.fullmatch(cleaned):
        return False
    digits = sum(character.isdigit() for character in cleaned)
    return 7 <= digits <= 15


def is_valid_email(value: str | None) -> bool:
    if value is None:
        return False
    return bool(_EMAIL_PATTERN.fullmatch(value.strip().lower()))


def is_valid_name(value: str | None) -> bool:
    if value is None:
        return False
    cleaned = " ".join(value.split())
    return 0 < len(cleaned) <= 200 and bool(
        _NAME_TOKEN_PATTERN.fullmatch(cleaned)
    )


def _clean_name_candidate(raw: str) -> str | None:
    cleaned = " ".join(raw.split()).strip(" ,.;:!?")
    cut = _NAME_CUT_WORDS.search(cleaned)
    if cut is not None:
        cleaned = cleaned[: cut.start()].strip(" ,.;:!?-")
    if not cleaned or not is_valid_name(cleaned):
        return None
    if cleaned.lower() in {
        "looking",
        "interested",
        "sorry",
        "here",
        "ready",
        "trying",
        "not",
    }:
        return None
    return cleaned


def _fallback_name_from_combined_message(text: str) -> str | None:
    """Extract a name from messages that pair a name with a phone/email."""
    if not (
        _PHONE_CANDIDATE_PATTERN.search(text)
        or _EMAIL_CANDIDATE_PATTERN.search(text)
    ):
        return None
    remaining = _EMAIL_CANDIDATE_PATTERN.sub(" ", text)
    remaining = _PHONE_CANDIDATE_PATTERN.sub(" ", remaining)
    tokens = re.findall(r"[^\W\d_][\w'’-]*", remaining, re.UNICODE)
    kept = [
        token
        for token in tokens
        if token.lower() not in _FALLBACK_NAME_STOPWORDS
    ]
    if not 1 <= len(kept) <= 4:
        return None
    candidate = " ".join(kept)
    if not all(token[0].isupper() for token in kept):
        return None
    return _clean_name_candidate(candidate)


def _extract_details_from_user_message(
    text: str,
) -> tuple[dict[str, str], set[str]]:
    updates: dict[str, str] = {}
    invalid: set[str] = set()

    phones: list[str] = []
    for match in _PHONE_CANDIDATE_PATTERN.finditer(text):
        candidate = match.group(0).strip().strip(",;")
        if _DATE_LIKE_PATTERN.fullmatch(candidate):
            continue
        digits = sum(character.isdigit() for character in candidate)
        context = text[max(0, match.start() - 24) : match.end() + 24]
        if (
            _PHONE_CONTEXT_NOISE.search(context)
            and not candidate.startswith("+")
            and not candidate.startswith("0")
        ):
            continue
        # Bare numeric strings shorter than a plausible phone number are more
        # likely to be budgets, counts, or identifiers.
        if (
            digits < 9
            and not candidate.startswith("+")
            and not candidate.startswith("0")
            and not re.search(r"[\s().-]", candidate)
        ):
            continue
        if is_valid_phone(candidate):
            phones.append(candidate)
    for match in _LABELED_PHONE_PATTERN.finditer(text):
        candidate = match.group("value").strip().strip(",;")
        if is_valid_phone(candidate):
            phones.append(candidate)
        elif any(character.isdigit() for character in candidate) or (
            candidate.lower() not in {"number", "still", "not", "here"}
        ):
            invalid.add("phone")
    if phones:
        updates["phone"] = phones[-1]

    emails: list[str] = []
    for match in _EMAIL_CANDIDATE_PATTERN.finditer(text):
        candidate = match.group(0).strip()
        if is_valid_email(candidate):
            emails.append(candidate.lower())
    for match in _LABELED_EMAIL_PATTERN.finditer(text):
        candidate = match.group("value").strip().strip(",;")
        if is_valid_email(candidate):
            emails.append(candidate.lower())
        elif candidate.lower() not in {"address", "is", "not", "here"}:
            invalid.add("email")
    if emails:
        updates["email"] = emails[-1]

    name: str | None = None
    for pattern in _LABELED_NAME_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            candidate = _clean_name_candidate(match.group("name"))
            if candidate is not None:
                name = candidate
                break
    if name is None:
        intro = _INTRO_NAME_PATTERN.search(text)
        if intro is not None:
            candidate = _clean_name_candidate(intro.group("name"))
            if candidate is not None:
                name = candidate
    if name is None:
        name = _fallback_name_from_combined_message(text)
    if name is not None:
        updates["name"] = name

    return updates, invalid


@dataclass(frozen=True)
class ContactCollectionState:
    """Contact details already provided in one conversation."""

    name: str | None = None
    phone: str | None = None
    email: str | None = None
    invalid_fields: tuple[str, ...] = ()
    last_requested_fields: tuple[str, ...] = ()

    @property
    def missing_required_fields(self) -> tuple[str, ...]:
        missing: list[str] = []
        if self.phone is None:
            missing.append("phone")
        if self.name is None:
            missing.append("name")
        return tuple(missing)

    @property
    def is_complete(self) -> bool:
        return self.name is not None and self.phone is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "phone": self.phone,
            "email": self.email,
            "invalid_fields": list(self.invalid_fields),
            "missing_required_fields": list(self.missing_required_fields),
        }


def requested_contact_fields(text: str) -> tuple[str, ...]:
    """Return which contact fields an assistant message asks the customer for."""
    if not is_contact_details_request(text):
        return ()
    lowered = text.lower()
    fields: list[str] = []
    if re.search(r"\b(?:phone|mobile|tel|number|call)\b", lowered):
        fields.append("phone")
    if re.search(r"\b(?:name)\b", lowered):
        fields.append("name")
    if re.search(r"\b(?:e-?mail)\b", lowered):
        fields.append("email")
    return tuple(fields)


def analyze_contact_state(
    messages: Sequence[LLMHistoryMessage],
) -> ContactCollectionState:
    """Derive known and missing contact details from one conversation only."""
    name: str | None = None
    phone: str | None = None
    email: str | None = None
    invalid: set[str] = set()

    for message in messages:
        if not isinstance(message, LLMMessage) or message.role != "user":
            continue
        updates, errors = _extract_details_from_user_message(message.content)
        invalid.update(errors)
        if "name" in updates:
            name = updates["name"]
            invalid.discard("name")
        if "phone" in updates:
            phone = updates["phone"]
            invalid.discard("phone")
        if "email" in updates:
            email = updates["email"]
            invalid.discard("email")

    last_requested: tuple[str, ...] = ()
    for message in reversed(messages):
        if isinstance(message, LLMMessage) and message.role == "assistant":
            last_requested = requested_contact_fields(message.content)
            break

    return ContactCollectionState(
        name=name,
        phone=phone,
        email=email,
        invalid_fields=tuple(sorted(invalid)),
        last_requested_fields=last_requested,
    )


def contact_request_reply(state: ContactCollectionState) -> str:
    """Return one short natural request for only the missing contact details."""
    missing = state.missing_required_fields
    asks_phone = "phone" in missing
    asks_name = "name" in missing
    if asks_phone and asks_name:
        return CONTACT_REQUEST_PHONE_AND_NAME
    if asks_phone:
        return CONTACT_REQUEST_PHONE
    if asks_name:
        return CONTACT_REQUEST_FULL_NAME
    return CONTACT_DETAILS_ALREADY_KNOWN


def normalize_contact_request_reply(
    candidate_reply: str,
    state: ContactCollectionState,
) -> str:
    """Ensure contact requests ask for phone + full name together, once."""
    if is_lead_consent_request(candidate_reply):
        return candidate_reply
    if not is_contact_details_request(candidate_reply):
        return candidate_reply
    return contact_request_reply(state)


def format_contact_state_for_prompt(state: ContactCollectionState) -> str:
    """Render trusted contact collection state for the agent prompt."""
    lines = [
        "- full name: "
        + (state.name if state.name is not None else "missing"),
        "- phone number: "
        + (state.phone if state.phone is not None else "missing"),
        "- email: "
        + (state.email if state.email is not None else "not provided (optional)"),
    ]
    if "phone" in state.invalid_fields or "email" in state.invalid_fields:
        lines.append(
            "- validation: a recently provided phone or email was invalid; "
            "ask for a valid value instead of saving it."
        )
    if state.missing_required_fields:
        if state.missing_required_fields == ("phone", "name"):
            lines.append(
                "- next contact step: ask for the phone number and full name "
                "together in one short natural message."
            )
        elif state.missing_required_fields == ("phone",):
            lines.append(
                "- next contact step: ask only for the missing phone number."
            )
        else:
            lines.append(
                "- next contact step: ask only for the missing full name."
            )
    else:
        lines.append(
            "- next contact step: phone number and full name are already "
            "known; do not ask for them again."
        )
    lines.append(
        "- contact collection: ask only for missing details; never repeat a "
        "contact question the customer has already answered."
    )
    return "\n".join(lines)


__all__ = [
    "CONTACT_DETAILS_ALREADY_KNOWN",
    "CONTACT_REQUEST_FULL_NAME",
    "CONTACT_REQUEST_PHONE",
    "CONTACT_REQUEST_PHONE_AND_NAME",
    "ContactCollectionState",
    "analyze_contact_state",
    "contact_request_reply",
    "format_contact_state_for_prompt",
    "is_valid_email",
    "is_valid_name",
    "is_valid_phone",
    "normalize_contact_request_reply",
    "requested_contact_fields",
]
