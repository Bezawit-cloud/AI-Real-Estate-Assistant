"""Deterministic escalation detection and structured handoff summaries."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from app.llm.client import LLMMessage, LLMToolResultMessage
from app.preferences import PREFERENCE_FIELDS, PreferenceValues
from app.util.redaction import redact_text

HandoffReason = Literal[
    "unanswerable",
    "legal_or_financial_advice",
    "complaint",
    "explicit_human_request",
    "other",
]

HANDOFF_REASONS = frozenset(
    {
        "unanswerable",
        "legal_or_financial_advice",
        "complaint",
        "explicit_human_request",
        "other",
    }
)

REQUIRED_HANDOFF_SUMMARY_KEYS = frozenset(
    {
        "customer_requirements",
        "saved_preferences",
        "properties_discussed",
        "reason",
        "reason_for_escalation",
        "contact_details",
        "suggested_next_action",
    }
)

_EXPLICIT_HUMAN_PATTERNS = (
    re.compile(
        r"\b(?:speak|talk|chat|connect|transfer|escalate|forward)\b"
        r".{0,60}\b(?:human|real\s+person|live\s+agent|agent|"
        r"representative|someone|staff|team)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:human|real\s+person|live\s+agent|customer\s+service|"
        r"representative|agent)\b.{0,50}\b(?:please|now|available|"
        r"right\s+away|immediately)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:i\s+)?(?:need|want|would\s+like|prefer)\s+"
        r"(?:a\s+)?(?:human|real\s+person|person|agent|representative)"
        r"(?:\s+(?:please|now))?\s*[.!?]?\s*$",
        re.IGNORECASE,
    ),
)

_NEGATED_HUMAN_REQUEST = re.compile(
    r"\b(?:don't|do\s+not|doesn't|does\s+not|no\s+need\s+to)\b"
    r".{0,30}\b(?:speak|talk|chat|connect|transfer|human|agent)\b",
    re.IGNORECASE,
)

_LEGAL_FINANCIAL_PATTERNS = (
    re.compile(
        r"\b(?:legal|lawyer|attorney|solicitor|notary|litigation|"
        r"lawsuit|court|sue|suing|evict|eviction|tenant\s+rights|"
        r"landlord\s+rights|contract\s+review|inheritance|probate|"
        r"title\s+deed|due\s+diligence|legally\s+binding)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:tax|taxes|taxation|capital\s+gains|stamp\s+duty|"
        r"mortgage|loan|financ(?:e|ing|ial)|pension|"
        r"investment\s+advice|financial\s+advice|good\s+investment|"
        r"should\s+i\s+invest|return\s+on\s+investment|roi|"
        r"interest\s+rate|insurance\s+advice)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is|would|will)\s+it\s+(?:be\s+)?(?:legal|lawful)\b",
        re.IGNORECASE,
    ),
)

_COMPLAINT_PATTERNS = (
    re.compile(
        r"\b(?:complaint|complain|grievance|bad\s+service|"
        r"poor\s+service|unacceptable\s+service|rude|misconduct|"
        r"discriminat(?:e|ed|ion)|harass(?:ed|ment)|"
        r"mistreat(?:ed|ment))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:report|escalate)\s+(?:a\s+)?(?:problem|issue|agent|"
        r"staff|service)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i(?:'m|\s+am)\s+(?:unhappy|dissatisfied|upset|angry)\s+"
        r"(?:with|about)\s+(?:the\s+)?(?:service|agent|staff|agency|"
        r"assistant|experience))\b",
        re.IGNORECASE,
    ),
)

_UNANSWERABLE_PATTERNS = (
    re.compile(
        r"\b(?:who\s+owns|who\s+(?:is|are)\s+the\s+owner|"
        r"property\s+owner|owner\s+of|owner(?:'s)?\s+"
        r"(?:name|phone|contact|details)|current\s+owner)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:school\s+district|school\s+rating|schools?\s+near|"
        r"crime\s+rate|noise\s+level|neighbou?rhood\s+"
        r"(?:demographics|safety|schools?|crime|noise)|"
        r"flood\s+(?:risk|zone)|air\s+quality)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:future\s+(?:price|value|appreciation)|price\s+forecast|"
        r"market\s+forecast|appreciation\s+rate|"
        r"guarantee(?:d)?\s+(?:return|rental|appreciation)|"
        r"can\s+you\s+guarantee)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:question\s+you\s+(?:can't|cannot)\s+answer|"
        r"something\s+you\s+(?:can't|cannot)\s+answer|"
        r"unanswerable\s+question)\b",
        re.IGNORECASE,
    ),
)

_ESCALATION_ORDER: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    ("legal_or_financial_advice", _LEGAL_FINANCIAL_PATTERNS),
    ("complaint", _COMPLAINT_PATTERNS),
    ("explicit_human_request", _EXPLICIT_HUMAN_PATTERNS),
    ("unanswerable", _UNANSWERABLE_PATTERNS),
)

HANDOFF_RECORDED_REPLY = (
    "Your request for a human agent has been recorded. A human has not "
    "responded yet."
)
HUMAN_NOT_RESPONDED_REPLY = (
    "I can't claim that a human agent has responded. I can record a request "
    "for a human agent to follow up."
)

ESCALATION_REPLIES: dict[str, str] = {
    "explicit_human_request": (
        "I've recorded your request for a human agent. A human has not "
        "responded yet; the agency will follow up."
    ),
    "complaint": (
        "I'm sorry about that. I've recorded your complaint for a human "
        "agent to review."
    ),
    "legal_or_financial_advice": (
        "I can't provide legal or financial advice. I've recorded a request "
        "for a human agent to review your question."
    ),
    "unanswerable": (
        "I can't answer that from the available property information. I've "
        "recorded a request for a human agent to review your question."
    ),
    "other": (
        "I've recorded a request for a human agent to review your question. "
        "A human has not responded yet."
    ),
}

_SUGGESTED_ACTIONS: dict[str, str] = {
    "explicit_human_request": (
        "Have a human agent contact the customer and follow up."
    ),
    "complaint": "Escalate the complaint to a human agent for review.",
    "legal_or_financial_advice": (
        "Have a human agent review the legal or financial question and "
        "avoid giving legal or financial advice."
    ),
    "unanswerable": (
        "Have a human agent review the unanswered question using trusted "
        "sources."
    ),
    "other": "Have a human agent review the conversation and follow up.",
}

_HUMAN_RESPONDED_PATTERNS = (
    re.compile(
        r"\b(?:human(?:\s+agent)?|agent|representative|person|someone|"
        r"staff|team)\b.{0,50}\b(?:has|have)\s+"
        r"(?:already\s+|just\s+|now\s+)?(?:responded|replied|answered)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:human(?:\s+agent)?|agent|representative|person|someone|"
        r"staff|team)\b.{0,50}\b(?:has|have)\s+"
        r"(?:contacted|called|messaged|emailed)\s+you\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:human(?:\s+agent)?|agent|representative|person|someone|"
        r"staff|team)\b.{0,50}\b(?:is|are)\s+"
        r"(?:now\s+)?(?:handling|reviewing|on\s+the\s+line|connected)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i(?:'ve|\s+have)?|we(?:'ve|\s+have)?)\s+"
        r"(?:connected|transferred)\s+you\s+(?:to|with)\s+"
        r"(?:a\s+|an\s+)?(?:human|agent|representative|person)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou(?:'re|\s+are)\s+(?:now\s+)?(?:speaking|talking|chatting|"
        r"connected)\s+(?:to|with)\s+(?:a\s+|an\s+)?"
        r"(?:human|agent|representative|person)\b",
        re.IGNORECASE,
    ),
)

NEGATED_HUMAN_RESPONSE = re.compile(
    r"\b(?:not|never|no)\b.{0,30}\b(?:responded|replied|answered|"
    r"contacted\s+you|called\s+you|handling|connected)\b",
    re.IGNORECASE,
)


def detect_escalation_reason(message: str) -> HandoffReason | None:
    """Return a deterministic escalation reason, or ``None``."""
    normalized = " ".join(message.split())
    if not normalized:
        return None
    if _NEGATED_HUMAN_REQUEST.search(normalized):
        for reason, patterns in _ESCALATION_ORDER:
            if reason == "explicit_human_request":
                continue
            if any(pattern.search(normalized) for pattern in patterns):
                return reason  # type: ignore[return-value]
        return None

    for reason, patterns in _ESCALATION_ORDER:
        if any(pattern.search(normalized) for pattern in patterns):
            return reason  # type: ignore[return-value]
    return None


def escalation_reply(reason: str) -> str:
    return ESCALATION_REPLIES.get(reason, ESCALATION_REPLIES["other"])


def suggested_next_action(reason: str) -> str:
    return _SUGGESTED_ACTIONS.get(reason, _SUGGESTED_ACTIONS["other"])


def claims_human_responded(text: str) -> bool:
    """Return whether text claims a human has already engaged with the customer."""
    normalized = " ".join(text.split())
    if not normalized:
        return False
    if NEGATED_HUMAN_RESPONSE.search(normalized):
        return False
    return any(pattern.search(normalized) for pattern in _HUMAN_RESPONDED_PATTERNS)


def _preferences_dict(preferences: PreferenceValues | Mapping[str, Any] | None) -> dict[str, Any]:
    if preferences is None:
        return {}
    if isinstance(preferences, PreferenceValues):
        raw = preferences.as_dict()
    else:
        raw = {field: preferences.get(field) for field in PREFERENCE_FIELDS}
    return {key: value for key, value in raw.items() if value is not None}


def _clean_property(item: Mapping[str, Any]) -> dict[str, Any] | None:
    property_id = item.get("id")
    if not isinstance(property_id, int) or isinstance(property_id, bool):
        return None
    cleaned: dict[str, Any] = {"id": property_id}
    for key in (
        "title",
        "listing_type",
        "property_type",
        "price_etb",
        "price_period",
        "bedrooms",
        "bathrooms",
        "size_sqm",
        "furnished",
        "status",
    ):
        value = item.get(key)
        if value is not None and isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
    area = item.get("area")
    if isinstance(area, Mapping) and isinstance(area.get("name"), str):
        cleaned["area"] = area["name"]
    elif isinstance(area, str) and area.strip():
        cleaned["area"] = area.strip()
    return cleaned


def extract_properties_discussed(history: Sequence[object]) -> list[dict[str, Any]]:
    """Extract property summaries from successful persisted tool results."""
    properties: dict[int, dict[str, Any]] = {}
    for message in history:
        if not isinstance(message, LLMToolResultMessage):
            continue
        for tool_result in message.tool_results:
            payload = tool_result.result
            if not isinstance(payload, dict) or payload.get("status") != "ok":
                continue
            data = payload.get("data")
            if not isinstance(data, dict):
                continue
            candidates: list[Any] = []
            if isinstance(data.get("properties"), list):
                candidates.extend(data["properties"])
            if isinstance(data.get("property"), dict):
                candidates.append(data["property"])
            if isinstance(data.get("alternatives"), list):
                for alternative in data["alternatives"]:
                    if isinstance(alternative, dict) and isinstance(
                        alternative.get("property"), dict
                    ):
                        candidates.append(alternative["property"])
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    continue
                cleaned = _clean_property(candidate)
                if cleaned is not None:
                    properties[cleaned["id"]] = cleaned
    return list(properties.values())


def build_handoff_summary(
    *,
    reason: str,
    preferences: PreferenceValues | Mapping[str, Any] | None,
    properties_discussed: Sequence[Mapping[str, Any]] = (),
    contact_details: Mapping[str, Any] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Build the trusted structured summary persisted with a handoff."""
    saved_preferences = _preferences_dict(preferences)
    cleaned_properties: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in properties_discussed:
        if not isinstance(item, Mapping):
            continue
        cleaned = _clean_property(item)
        if cleaned is None or cleaned["id"] in seen:
            continue
        seen.add(cleaned["id"])
        cleaned_properties.append(cleaned)

    cleaned_contact: dict[str, Any] | None = None
    if contact_details:
        candidate = {
            key: value
            for key, value in contact_details.items()
            if key in {"name", "phone", "email"} and value is not None
        }
        if candidate:
            cleaned_contact = candidate

    summary: dict[str, Any] = {
        "customer_requirements": dict(saved_preferences),
        "saved_preferences": dict(saved_preferences),
        "properties_discussed": cleaned_properties,
        "reason": reason,
        "reason_for_escalation": reason,
        "contact_details": cleaned_contact,
        "suggested_next_action": suggested_next_action(reason),
    }
    if note is not None and note.strip():
        summary["note"] = redact_text(note.strip())
    return summary


def validate_handoff_summary(summary: Any) -> None:
    """Raise ``ValueError`` unless a handoff summary is structured."""
    if not isinstance(summary, dict):
        raise ValueError("handoff summary must be an object")
    missing = REQUIRED_HANDOFF_SUMMARY_KEYS - set(summary)
    if missing:
        raise ValueError(f"handoff summary is missing keys: {sorted(missing)}")
    if not isinstance(summary.get("saved_preferences"), dict):
        raise ValueError("saved_preferences must be an object")
    if not isinstance(summary.get("customer_requirements"), dict):
        raise ValueError("customer_requirements must be an object")
    if not isinstance(summary.get("properties_discussed"), list):
        raise ValueError("properties_discussed must be a list")
    if summary.get("reason") not in HANDOFF_REASONS:
        raise ValueError("summary reason is invalid")
    if not isinstance(summary.get("suggested_next_action"), str) or not summary[
        "suggested_next_action"
    ].strip():
        raise ValueError("suggested_next_action must not be blank")
    contact = summary.get("contact_details")
    if contact is not None and not isinstance(contact, dict):
        raise ValueError("contact_details must be an object or null")


def summary_has_contact(summary: Mapping[str, Any]) -> bool:
    contact = summary.get("contact_details")
    return isinstance(contact, Mapping) and any(
        value is not None for value in contact.values()
    )
