"""Database writes for consented leads, viewing requests, and handoffs."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.conversations import ensure_conversation
from app.db.models import ConsentRecord, Handoff, Lead, ViewingRequest

LEAD_CAPTURE_PURPOSE = "lead_capture"


class ConsentRequiredError(Exception):
    """Raised when a lead is attempted without a granted consent record."""


def record_consent(
    session: Session,
    *,
    conversation_id: str,
    purpose: str,
    wording_shown: str,
    granted: bool,
) -> ConsentRecord:
    """Create an append-only consent record for one conversation."""
    conversation_id = conversation_id.strip()
    if not conversation_id:
        raise ValueError("conversation_id must not be blank")
    ensure_conversation(session, conversation_id)

    consent = ConsentRecord(
        conversation_id=conversation_id,
        purpose=purpose,
        wording_shown=wording_shown,
        granted=granted,
    )
    session.add(consent)
    session.flush()
    return consent


def get_consent(session: Session, consent_id: int) -> ConsentRecord | None:
    return session.get(ConsentRecord, consent_id)


def find_duplicate_lead(
    session: Session,
    *,
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int],
) -> Lead | None:
    """Find an existing lead for the same contact and property, if any."""
    contact_conditions = []
    if phone:
        contact_conditions.append(Lead.phone == phone)
    if email:
        contact_conditions.append(func.lower(Lead.email) == email.lower())
    if not contact_conditions:
        return None

    property_condition = (
        Lead.property_id.is_(None)
        if property_id is None
        else Lead.property_id == property_id
    )
    return session.scalar(
        select(Lead)
        .where(property_condition, or_(*contact_conditions))
        .order_by(Lead.id)
        .limit(1)
    )


def create_lead(
    session: Session,
    *,
    consent_id: int,
    conversation_id: str,
    name: str,
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int],
) -> Lead:
    """Insert a lead only when consent belongs to the same conversation."""
    consent = get_consent(session, consent_id)
    if (
        consent is None
        or not consent.granted
        or consent.purpose != LEAD_CAPTURE_PURPOSE
        or consent.conversation_id != conversation_id
    ):
        raise ConsentRequiredError(
            "A granted lead-capture consent record for this conversation "
            "is required."
        )

    lead = Lead(
        consent_id=consent_id,
        name=name,
        phone=phone,
        email=email,
        property_id=property_id,
        status="new",
    )
    session.add(lead)
    session.flush()
    return lead


def create_viewing_request(
    session: Session,
    *,
    property_id: int,
    name: str,
    phone: Optional[str],
    email: Optional[str],
    preferred_time_text: Optional[str],
) -> ViewingRequest:
    """Insert a viewing request; status is always the requested state."""
    request = ViewingRequest(
        property_id=property_id,
        name=name,
        phone=phone,
        email=email,
        preferred_time_text=preferred_time_text,
        status="requested",
    )
    session.add(request)
    session.flush()
    return request


def create_handoff(
    session: Session,
    *,
    reason: str,
    note: Optional[str],
    customer_name: Optional[str],
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int],
) -> Handoff:
    """Insert an open handoff record; a human has not yet responded."""
    handoff = Handoff(
        reason=reason,
        note=note,
        customer_name=customer_name,
        phone=phone,
        email=email,
        property_id=property_id,
        status="open",
    )
    session.add(handoff)
    session.flush()
    return handoff
