"""Persistence helpers for per-conversation customer preferences."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.conversations import ensure_conversation
from app.db.models import Conversation, CustomerPreference
from app.preferences import PREFERENCE_FIELDS, PreferenceValues


def _clean_conversation_id(conversation_id: str) -> str:
    cleaned = conversation_id.strip()
    if not cleaned:
        raise ValueError("conversation_id must not be blank")
    return cleaned


def load_preferences(session: Session, conversation_id: str) -> PreferenceValues:
    """Load one conversation's preferences, or an empty value set."""
    cleaned_id = _clean_conversation_id(conversation_id)
    row = session.get(CustomerPreference, cleaned_id)
    if row is None:
        return PreferenceValues()
    return PreferenceValues(
        area=row.area,
        min_budget_etb=row.min_budget_etb,
        max_budget_etb=row.max_budget_etb,
        property_type=row.property_type,
        bedrooms=row.bedrooms,
        listing_type=row.listing_type,
        furnished=row.furnished,
    )


def save_preferences(
    session: Session,
    conversation_id: str,
    changes: Mapping[str, Any],
) -> PreferenceValues:
    """Apply only the supplied preference fields for one conversation.

    A value of ``None`` explicitly clears that field. Omitted fields are
    preserved. The merged result is validated before anything is written.
    """
    cleaned_id = _clean_conversation_id(conversation_id)
    unknown = set(changes) - set(PREFERENCE_FIELDS)
    if unknown:
        raise ValueError(f"unknown preference fields: {sorted(unknown)}")

    current = load_preferences(session, cleaned_id)
    if not changes:
        return current

    proposed = current.as_dict()
    proposed.update(changes)
    values = PreferenceValues(**proposed)

    row = session.get(CustomerPreference, cleaned_id)
    if row is None:
        if values.is_empty:
            return values
        ensure_conversation(session, cleaned_id)
        row = CustomerPreference(conversation_id=cleaned_id)
        session.add(row)

    changed = False
    for field_name in PREFERENCE_FIELDS:
        new_value = getattr(values, field_name)
        if getattr(row, field_name) != new_value:
            setattr(row, field_name, new_value)
            changed = True

    if changed:
        row.updated_at = func.now()
        conversation = session.get(Conversation, cleaned_id)
        if conversation is not None:
            conversation.updated_at = func.now()
        session.flush()

    return values
