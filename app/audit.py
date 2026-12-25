"""Read-only conversation audit trail built from existing Week 5 records.

The audit builder uses only tables already present in the schema. Customer
contact details are masked in the returned structure and renderer; free-text
phone numbers and email addresses are redacted with the existing best-effort
redaction helper.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import (
    ConsentRecord,
    Conversation,
    ConversationMessage,
    CustomerPreference,
    Handoff,
    Lead,
    ViewingRequest,
)
from app.preferences import (
    PreferenceValues,
    merge_preferences,
    parse_preference_update,
)
from app.privacy import retention_policy
from app.util.redaction import SENSITIVE_TOOL_ARGUMENTS, redact_text


def _clean_conversation_id(conversation_id: str) -> str:
    cleaned = conversation_id.strip()
    if not cleaned:
        raise ValueError("conversation_id must not be blank")
    return cleaned


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def mask_name(value: str | None) -> str | None:
    """Return a minimally identifying masked customer name."""
    if value is None:
        return None
    cleaned = " ".join(value.split())
    if not cleaned:
        return None
    return f"{cleaned[0].upper()}***"


def mask_phone(value: str | None) -> str | None:
    """Return only a short suffix of a phone number, never the full value."""
    if value is None:
        return None
    digits = "".join(character for character in value if character.isdigit())
    if not digits:
        return "***"
    if len(digits) <= 3:
        return "***"
    return f"***{digits[-3:]}"


def mask_email(value: str | None) -> str | None:
    """Hide both the local part and domain of an email address."""
    if value is None:
        return None
    if not value.strip():
        return None
    return "***@***"


def _masked_contact(
    *,
    name: str | None = None,
    phone: str | None = None,
    email: str | None = None,
) -> dict[str, str | None] | None:
    contact: dict[str, str | None] = {}
    if name is not None and name.strip():
        contact["name"] = mask_name(name)
    if phone is not None and phone.strip():
        contact["phone"] = mask_phone(phone)
    if email is not None and email.strip():
        contact["email"] = mask_email(email)
    return contact or None


def _contact_replacements(
    contacts: list[tuple[str | None, str | None, str | None]],
) -> list[tuple[str, str]]:
    replacements: dict[str, str] = {}
    for name, phone, email in contacts:
        for raw, masked in (
            (name, mask_name(name)),
            (phone, mask_phone(phone)),
            (email, mask_email(email)),
        ):
            if raw is None or masked is None:
                continue
            cleaned = raw.strip()
            if cleaned:
                replacements[cleaned] = masked
            if name is not None and raw == name:
                for token in cleaned.split():
                    if len(token) >= 2:
                        replacements.setdefault(token, mask_name(token) or "***")
    return sorted(
        replacements.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )


_INTRODUCED_NAME_PATTERN = re.compile(
    r"(?P<prefix>\bmy name is\s+)"
    r"(?P<name>[^\W\d_][\w'’-]*(?:\s+[^\W\d_][\w'’-]*){0,3})",
    re.IGNORECASE,
)


def _make_redactor(
    contacts: list[tuple[str | None, str | None, str | None]],
) -> Callable[[str], str]:
    replacements = _contact_replacements(contacts)

    def redact(value: str) -> str:
        sanitized = value
        for raw, masked in replacements:
            sanitized = re.sub(
                re.escape(raw),
                lambda _match, replacement=masked: replacement,
                sanitized,
                flags=re.IGNORECASE,
            )
        sanitized = _INTRODUCED_NAME_PATTERN.sub(
            lambda match: (
                match.group("prefix")
                + (mask_name(match.group("name")) or "***")
            ),
            sanitized,
        )
        redacted = redact_text(sanitized)
        return redacted if redacted is not None else sanitized

    return redact


def _sanitize_payload(value: Any, redact: Callable[[str], str]) -> Any:
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for key, child in value.items():
            if key in SENSITIVE_TOOL_ARGUMENTS:
                sanitized[str(key)] = raw_redacted_marker(child)
            else:
                sanitized[str(key)] = _sanitize_payload(child, redact)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_payload(item, redact) for item in value]
    if isinstance(value, str):
        return redact(value)
    return value


def raw_redacted_marker(value: Any) -> Any:
    """Return ``[redacted]`` for present sensitive values, preserving null."""
    return None if value is None else "[redacted]"


def _mask_summary(
    summary: Any,
    redact: Callable[[str], str],
) -> Any:
    if not isinstance(summary, Mapping):
        return summary
    masked: dict[str, Any] = {}
    for key, value in summary.items():
        if key == "contact_details" and isinstance(value, Mapping):
            masked[key] = _masked_contact(
                name=_optional_text(value.get("name")),
                phone=_optional_text(value.get("phone")),
                email=_optional_text(value.get("email")),
            )
        elif key in SENSITIVE_TOOL_ARGUMENTS:
            masked[key] = raw_redacted_marker(value)
        elif isinstance(value, Mapping):
            masked[key] = _mask_summary(value, redact)
        elif isinstance(value, list):
            masked[key] = [
                _mask_summary(item, redact)
                if isinstance(item, Mapping)
                else redact(item)
                if isinstance(item, str)
                else item
                for item in value
            ]
        elif isinstance(value, str):
            masked[key] = redact(value)
        else:
            masked[key] = value
    return masked


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _preference_updates(
    messages: list[ConversationMessage],
) -> list[dict[str, Any]]:
    """Reconstruct preference updates from persisted user messages.

    The schema stores only the current preference row, so the audit timeline is
    derived with the same deterministic parser used by the runtime.
    """
    current = PreferenceValues()
    updates: list[dict[str, Any]] = []
    for message in messages:
        if message.message_type != "user":
            continue
        payload = message.payload if isinstance(message.payload, Mapping) else {}
        content = payload.get("content")
        if not isinstance(content, str):
            continue
        patch = parse_preference_update(content)
        merged = merge_preferences(current, patch)
        if merged.changed_fields or merged.clarification:
            updates.append(
                {
                    "message_id": message.id,
                    "created_at": _iso(message.created_at),
                    "applied": bool(merged.changed_fields),
                    "changed_fields": {
                        field_name: getattr(merged.values, field_name)
                        for field_name in merged.changed_fields
                    },
                    "clarification": merged.clarification,
                }
            )
        current = merged.values
    return updates


def build_conversation_audit(
    session: Session,
    conversation_id: str,
) -> dict[str, Any]:
    """Return a masked, JSON-serializable audit trail for one conversation."""
    cleaned_id = _clean_conversation_id(conversation_id)
    conversation = session.get(Conversation, cleaned_id)
    message_rows = list(
        session.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == cleaned_id)
            .order_by(ConversationMessage.id)
        ).all()
    )
    consent_rows = list(
        session.scalars(
            select(ConsentRecord)
            .where(ConsentRecord.conversation_id == cleaned_id)
            .order_by(ConsentRecord.id)
        ).all()
    )
    lead_rows = list(
        session.scalars(
            select(Lead)
            .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
            .where(ConsentRecord.conversation_id == cleaned_id)
            .order_by(Lead.id)
        ).all()
    )
    viewing_rows = list(
        session.scalars(
            select(ViewingRequest)
            .where(ViewingRequest.conversation_id == cleaned_id)
            .order_by(ViewingRequest.id)
        ).all()
    )
    handoff_rows = list(
        session.scalars(
            select(Handoff)
            .where(Handoff.conversation_id == cleaned_id)
            .order_by(Handoff.id)
        ).all()
    )

    preference_row = session.get(CustomerPreference, cleaned_id)
    preferences = None
    if preference_row is not None:
        preferences = {
            "values": PreferenceValues(
                area=preference_row.area,
                min_budget_etb=preference_row.min_budget_etb,
                max_budget_etb=preference_row.max_budget_etb,
                bedrooms=preference_row.bedrooms,
                property_type=preference_row.property_type,
                listing_type=preference_row.listing_type,
                furnished=preference_row.furnished,
            ).as_dict(),
            "updated_at": _iso(preference_row.updated_at),
        }

    contact_sources: list[tuple[str | None, str | None, str | None]] = []
    for lead_row in lead_rows:
        contact_sources.append(
            (lead_row.name, lead_row.phone, lead_row.email)
        )
    for viewing_row in viewing_rows:
        contact_sources.append(
            (viewing_row.name, viewing_row.phone, viewing_row.email)
        )
    for handoff_row in handoff_rows:
        contact_sources.append(
            (
                handoff_row.customer_name,
                handoff_row.phone,
                handoff_row.email,
            )
        )
        summary = handoff_row.summary
        if isinstance(summary, Mapping):
            contact = summary.get("contact_details")
            if isinstance(contact, Mapping):
                contact_sources.append(
                    (
                        _optional_text(contact.get("name")),
                        _optional_text(contact.get("phone")),
                        _optional_text(contact.get("email")),
                    )
                )
    redact = _make_redactor(contact_sources)

    sanitized_messages = [
        {
            "id": message.id,
            "message_type": message.message_type,
            "created_at": _iso(message.created_at),
            "payload": _sanitize_payload(message.payload, redact),
        }
        for message in message_rows
    ]

    return {
        "conversation_id": cleaned_id,
        "conversation_found": conversation is not None,
        "retention_policy": retention_policy(),
        "conversation": (
            {
                "id": conversation.id,
                "created_at": _iso(conversation.created_at),
                "updated_at": _iso(conversation.updated_at),
            }
            if conversation is not None
            else None
        ),
        "messages": sanitized_messages,
        "preferences": preferences,
        "preference_updates": _preference_updates(message_rows),
        "consents": [
            {
                "id": row.id,
                "purpose": row.purpose,
                "granted": row.granted,
                "wording_shown": row.wording_shown,
                "created_at": _iso(row.created_at),
            }
            for row in consent_rows
        ],
        "leads": [
            {
                "id": row.id,
                "status": row.status,
                "property_id": row.property_id,
                "consent_id": row.consent_id,
                "contact": _masked_contact(
                    name=row.name,
                    phone=row.phone,
                    email=row.email,
                ),
                "created_at": _iso(row.created_at),
            }
            for row in lead_rows
        ],
        "viewing_requests": [
            {
                "id": row.id,
                "status": row.status,
                "property_id": row.property_id,
                "lead_id": row.lead_id,
                "consent_id": row.consent_id,
                "preferred_time_text": redact(row.preferred_time_text)
                if row.preferred_time_text is not None
                else None,
                "contact": _masked_contact(
                    name=row.name,
                    phone=row.phone,
                    email=row.email,
                ),
                "created_at": _iso(row.created_at),
            }
            for row in viewing_rows
        ],
        "handoffs": [
            {
                "id": row.id,
                "status": row.status,
                "reason": row.reason,
                "property_id": row.property_id,
                "lead_id": row.lead_id,
                "consent_id": row.consent_id,
                "note": redact(row.note) if row.note is not None else None,
                "contact": _masked_contact(
                    name=row.customer_name,
                    phone=row.phone,
                    email=row.email,
                ),
                "summary": _mask_summary(row.summary, redact),
                "created_at": _iso(row.created_at),
            }
            for row in handoff_rows
        ],
    }


def list_conversation_summaries(
    session: Session,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return non-sensitive conversation counts for inspection."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    conversations = list(
        session.scalars(
            select(Conversation)
            .order_by(Conversation.updated_at.desc(), Conversation.id)
            .limit(limit)
        ).all()
    )
    summaries: list[dict[str, Any]] = []
    for conversation in conversations:
        conversation_id = conversation.id
        preference = session.get(CustomerPreference, conversation_id)
        consent_count = session.scalar(
            select(func.count())
            .select_from(ConsentRecord)
            .where(ConsentRecord.conversation_id == conversation_id)
        )
        lead_count = session.scalar(
            select(func.count())
            .select_from(Lead)
            .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
            .where(ConsentRecord.conversation_id == conversation_id)
        )
        viewing_count = session.scalar(
            select(func.count())
            .select_from(ViewingRequest)
            .where(ViewingRequest.conversation_id == conversation_id)
        )
        handoff_count = session.scalar(
            select(func.count())
            .select_from(Handoff)
            .where(Handoff.conversation_id == conversation_id)
        )
        message_count = session.scalar(
            select(func.count())
            .select_from(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation_id)
        )
        summaries.append(
            {
                "id": conversation_id,
                "created_at": _iso(conversation.created_at),
                "updated_at": _iso(conversation.updated_at),
                "message_count": int(message_count or 0),
                "has_preferences": preference is not None,
                "consent_count": int(consent_count or 0),
                "lead_count": int(lead_count or 0),
                "viewing_request_count": int(viewing_count or 0),
                "handoff_count": int(handoff_count or 0),
            }
        )
    return summaries


def render_conversation_audit(audit: Mapping[str, Any]) -> str:
    """Render a masked conversation audit trail as readable text."""
    lines: list[str] = [
        f"Conversation audit: {audit.get('conversation_id')}",
    ]
    conversation = audit.get("conversation")
    if not audit.get("conversation_found") or not isinstance(conversation, Mapping):
        lines.append("Conversation not found.")
        return "\n".join(lines)

    lines.extend(
        [
            f"Created: {conversation.get('created_at')}",
            f"Updated: {conversation.get('updated_at')}",
            "",
            f"Messages ({len(audit.get('messages', []))}):",
        ]
    )
    for message in audit.get("messages", []):
        payload = message.get("payload", {})
        lines.append(
            f"  #{message.get('id')} [{message.get('message_type')}] "
            f"{message.get('created_at')}: {_message_summary(payload)}"
        )

    responsibilities = audit.get("preferences")
    lines.extend(["", "Current preferences:"])
    if isinstance(responsibilities, Mapping):
        values = responsibilities.get("values")
        if isinstance(values, Mapping):
            for field_name, value in values.items():
                if value is not None:
                    lines.append(f"  - {field_name}: {value}")
        lines.append(f"  updated_at: {responsibilities.get('updated_at')}")
    else:
        lines.append("  (none saved)")

    lines.extend(
        [
            "",
            f"Preference updates ({len(audit.get('preference_updates', []))}):",
        ]
    )
    for update in audit.get("preference_updates", []):
        lines.append(
            f"  message #{update.get('message_id')} at "
            f"{update.get('created_at')}: changes="
            f"{update.get('changed_fields')} clarification="
            f"{update.get('clarification')}"
        )

    lines.extend(
        ["", f"Consent records ({len(audit.get('consents', []))}):"]
    )
    for consent in audit.get("consents", []):
        lines.append(
            f"  #{consent.get('id')} {consent.get('created_at')} "
            f"granted={consent.get('granted')} purpose={consent.get('purpose')} "
            f"wording={consent.get('wording_shown')!r}"
        )

    lines.extend(["", f"Leads ({len(audit.get('leads', []))}):"])
    for lead in audit.get("leads", []):
        lines.append(
            f"  #{lead.get('id')} status={lead.get('status')} "
            f"property_id={lead.get('property_id')} "
            f"consent_id={lead.get('consent_id')} contact={lead.get('contact')}"
        )

    lines.extend(
        [
            "",
            f"Viewing requests ({len(audit.get('viewing_requests', []))}):",
        ]
    )
    for request in audit.get("viewing_requests", []):
        lines.append(
            f"  #{request.get('id')} status={request.get('status')} "
            f"property_id={request.get('property_id')} "
            f"lead_id={request.get('lead_id')} "
            f"consent_id={request.get('consent_id')} "
            f"preferred_time={request.get('preferred_time_text')!r} "
            f"contact={request.get('contact')}"
        )

    lines.extend(["", f"Handoffs ({len(audit.get('handoffs', []))}):"])
    for handoff in audit.get("handoffs", []):
        lines.append(
            f"  #{handoff.get('id')} status={handoff.get('status')} "
            f"reason={handoff.get('reason')} lead_id={handoff.get('lead_id')} "
            f"consent_id={handoff.get('consent_id')} "
            f"contact={handoff.get('contact')}"
        )
        lines.append(f"    note: {handoff.get('note')!r}")
        lines.append(f"    summary: {handoff.get('summary')}")
    return "\n".join(lines)


def _message_summary(payload: Any) -> str:
    if not isinstance(payload, Mapping):
        return str(payload)
    if payload.get("role") in {"user", "assistant"}:
        return str(payload.get("content", ""))
    if "tool_calls" in payload:
        calls = payload.get("tool_calls") or []
        return "tool_calls=" + ", ".join(
            f"{call.get('name')}({call.get('arguments')})"
            for call in calls
            if isinstance(call, Mapping)
        )
    if "tool_results" in payload:
        results = payload.get("tool_results") or []
        return "tool_results=" + ", ".join(
            f"{result.get('name')}:{result.get('result', {}).get('status')}"
            for result in results
            if isinstance(result, Mapping)
        )
    return str(payload)


def render_conversation_list(summaries: list[Mapping[str, Any]]) -> str:
    """Render conversation summaries as a compact readable table."""
    if not summaries:
        return "No conversations found."
    lines = [
        "Conversation ID | messages | prefs | consents | leads | viewings | handoffs | updated"
    ]
    for summary in summaries:
        lines.append(
            f"{summary.get('id')} | {summary.get('message_count')} | "
            f"{'yes' if summary.get('has_preferences') else 'no'} | "
            f"{summary.get('consent_count')} | {summary.get('lead_count')} | "
            f"{summary.get('viewing_request_count')} | "
            f"{summary.get('handoff_count')} | {summary.get('updated_at')}"
        )
    return "\n".join(lines)
