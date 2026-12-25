"""Database writes for consented leads, viewing requests, and handoffs."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.conversations import ensure_conversation
from app.db.models import ConsentRecord, Handoff, Lead, Property, ViewingRequest
from app.handoff import (
    HANDOFF_REASONS,
    summary_has_contact,
    validate_handoff_summary,
)
from app.util.redaction import redact_text

LEAD_CAPTURE_PURPOSE = "lead_capture"
CONTACT_STORAGE_PURPOSE = "contact_storage"
CONTACT_STORAGE_PURPOSES = frozenset(
    {LEAD_CAPTURE_PURPOSE, CONTACT_STORAGE_PURPOSE}
)

VIEWING_STATUSES = frozenset({"requested", "confirmed", "declined"})
VIEWING_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "requested": frozenset({"confirmed", "declined"}),
    "confirmed": frozenset(),
    "declined": frozenset(),
}

LEAD_STATUSES = frozenset(
    {"new", "contacted", "qualified", "closed", "do_not_contact"}
)
LEAD_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "new": frozenset({"contacted", "qualified", "closed", "do_not_contact"}),
    "contacted": frozenset({"qualified", "closed", "do_not_contact"}),
    "qualified": frozenset({"closed", "do_not_contact"}),
    "closed": frozenset({"do_not_contact"}),
    "do_not_contact": frozenset(),
}


class ConsentRequiredError(Exception):
    """Raised when contact storage lacks a valid consent record."""


class DoNotContactError(Exception):
    """Raised when a contact is blocked by do_not_contact."""


class DuplicateLeadError(Exception):
    """Raised when a matching lead already exists."""


class LeadNotFoundError(Exception):
    """Raised when a trusted status change targets a missing lead."""


class InvalidLeadStatusError(ValueError):
    """Raised for a status outside the supported lead lifecycle."""


class InvalidLeadTransitionError(ValueError):
    """Raised for a disallowed lead lifecycle transition."""


class PropertyNotFoundError(Exception):
    """Raised when a referenced property does not exist."""


class ViewingRequestNotFoundError(Exception):
    """Raised when a trusted status change targets a missing viewing request."""


class InvalidViewingStatusError(ValueError):
    """Raised for a status outside the supported viewing lifecycle."""


class InvalidViewingTransitionError(ValueError):
    """Raised for a disallowed viewing request transition."""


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
    if not purpose or not purpose.strip():
        raise ValueError("purpose must not be blank")
    if not wording_shown or not wording_shown.strip():
        raise ValueError("wording_shown must not be blank")
    if not isinstance(granted, bool):
        raise TypeError("granted must be a boolean")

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


def get_latest_consent(
    session: Session,
    *,
    conversation_id: str,
    purpose: str = LEAD_CAPTURE_PURPOSE,
) -> ConsentRecord | None:
    """Return the newest consent record for a conversation and purpose."""
    return session.scalar(
        select(ConsentRecord)
        .where(
            ConsentRecord.conversation_id == conversation_id,
            ConsentRecord.purpose == purpose,
        )
        .order_by(ConsentRecord.id.desc())
        .limit(1)
    )


def get_granted_lead_capture_consent(
    session: Session,
    conversation_id: str,
) -> ConsentRecord | None:
    """Return the current lead-capture consent only when it is granted."""
    consent = get_latest_consent(
        session,
        conversation_id=conversation_id,
        purpose=LEAD_CAPTURE_PURPOSE,
    )
    if consent is None or not consent.granted:
        return None
    return consent


def is_valid_lead_capture_consent(
    session: Session,
    *,
    consent_id: int,
    conversation_id: str,
) -> bool:
    """Verify the consent exists, belongs to the conversation, and is current."""
    consent = get_consent(session, consent_id)
    if (
        consent is None
        or not consent.granted
        or consent.purpose != LEAD_CAPTURE_PURPOSE
        or consent.conversation_id != conversation_id
    ):
        return False
    latest = get_latest_consent(
        session,
        conversation_id=conversation_id,
        purpose=LEAD_CAPTURE_PURPOSE,
    )
    return latest is not None and latest.id == consent.id and latest.granted


def get_latest_contact_storage_consent(
    session: Session,
    conversation_id: str,
) -> ConsentRecord | None:
    """Return the newest consent record accepted for contact storage."""
    return session.scalar(
        select(ConsentRecord)
        .where(
            ConsentRecord.conversation_id == conversation_id,
            ConsentRecord.purpose.in_(sorted(CONTACT_STORAGE_PURPOSES)),
        )
        .order_by(ConsentRecord.id.desc())
        .limit(1)
    )


def is_valid_contact_storage_consent(
    session: Session,
    *,
    consent_id: int,
    conversation_id: str,
) -> bool:
    """Verify a current conversation-scoped consent authorizes contact storage.

    The newest record across all accepted contact-storage purposes is
    authoritative, so a later refusal under any accepted purpose revokes
    earlier grants.
    """
    consent = get_consent(session, consent_id)
    if (
        consent is None
        or not consent.granted
        or consent.purpose not in CONTACT_STORAGE_PURPOSES
        or consent.conversation_id != conversation_id
    ):
        return False
    latest = get_latest_contact_storage_consent(session, conversation_id)
    return latest is not None and latest.id == consent.id and latest.granted


def get_latest_granted_contact_storage_consent(
    session: Session,
    conversation_id: str,
) -> ConsentRecord | None:
    """Return the newest contact-storage consent only when it is granted."""
    latest = get_latest_contact_storage_consent(session, conversation_id)
    if latest is None or not latest.granted:
        return None
    return latest


def _normalized_phone_digits(phone: str) -> str:
    return "".join(character for character in phone if character.isdigit())


def _contact_conditions(
    phone: Optional[str],
    email: Optional[str],
) -> list:
    conditions = []
    if phone:
        digits = _normalized_phone_digits(phone)
        if digits:
            conditions.append(
                func.regexp_replace(Lead.phone, "[^0-9]", "", "g") == digits
            )
        else:
            conditions.append(Lead.phone == phone)
    if email:
        conditions.append(
            func.lower(func.btrim(Lead.email)) == email.strip().lower()
        )
    return conditions


def _viewing_contact_conditions(
    phone: Optional[str],
    email: Optional[str],
) -> list:
    conditions = []
    if phone:
        digits = _normalized_phone_digits(phone)
        if digits:
            conditions.append(
                func.regexp_replace(
                    ViewingRequest.phone,
                    "[^0-9]",
                    "",
                    "g",
                )
                == digits
            )
        else:
            conditions.append(ViewingRequest.phone == phone)
    if email:
        conditions.append(
            func.lower(func.btrim(ViewingRequest.email))
            == email.strip().lower()
        )
    return conditions


def _duplicate_query(
    *,
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int],
):
    conditions = _contact_conditions(phone, email)
    if not conditions:
        return None
    property_condition = (
        Lead.property_id.is_(None)
        if property_id is None
        else Lead.property_id == property_id
    )
    return select(Lead).where(property_condition, or_(*conditions))


def find_duplicate_lead(
    session: Session,
    *,
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int],
    conversation_id: Optional[str] = None,
) -> Lead | None:
    """Find an existing lead for the same contact and property.

    When ``conversation_id`` is supplied, only leads created from that
    conversation's consent records are considered.
    """
    statement = _duplicate_query(
        phone=phone,
        email=email,
        property_id=property_id,
    )
    if statement is None:
        return None
    if conversation_id is not None:
        statement = statement.join(
            ConsentRecord,
            Lead.consent_id == ConsentRecord.id,
        ).where(ConsentRecord.conversation_id == conversation_id)
    return session.scalar(statement.order_by(Lead.id).limit(1))


def find_duplicate_lead_elsewhere(
    session: Session,
    *,
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int],
    conversation_id: str,
) -> Lead | None:
    """Find a matching lead belonging to a different conversation."""
    statement = _duplicate_query(
        phone=phone,
        email=email,
        property_id=property_id,
    )
    if statement is None:
        return None
    statement = statement.join(
        ConsentRecord,
        Lead.consent_id == ConsentRecord.id,
    ).where(
        or_(
            ConsentRecord.conversation_id.is_(None),
            ConsentRecord.conversation_id != conversation_id,
        )
    )
    return session.scalar(statement.order_by(Lead.id).limit(1))


def find_do_not_contact_lead(
    session: Session,
    *,
    phone: Optional[str],
    email: Optional[str],
) -> Lead | None:
    """Find any do_not_contact lead matching the supplied contact details."""
    conditions = _contact_conditions(phone, email)
    if not conditions:
        return None
    statement = (
        select(Lead)
        .where(Lead.status == "do_not_contact", or_(*conditions))
        .order_by(Lead.id)
        .limit(1)
    )
    return session.scalar(statement)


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
    """Insert a lead only when consent is current and contact is allowed."""
    if not is_valid_lead_capture_consent(
        session,
        consent_id=consent_id,
        conversation_id=conversation_id,
    ):
        raise ConsentRequiredError(
            "A granted lead-capture consent record for this conversation "
            "is required."
        )

    if find_do_not_contact_lead(session, phone=phone, email=email) is not None:
        raise DoNotContactError(
            "This contact has requested not to be contacted."
        )

    if find_duplicate_lead(
        session,
        phone=phone,
        email=email,
        property_id=property_id,
        conversation_id=conversation_id,
    ) is not None:
        raise DuplicateLeadError("A matching lead already exists.")
    if find_duplicate_lead_elsewhere(
        session,
        phone=phone,
        email=email,
        property_id=property_id,
        conversation_id=conversation_id,
    ) is not None:
        raise DuplicateLeadError("A matching lead already exists.")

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


def find_latest_lead_for_conversation(
    session: Session,
    *,
    conversation_id: str,
) -> Lead | None:
    """Return the latest lead linked to this conversation's consent records."""
    return session.scalar(
        select(Lead)
        .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
        .where(ConsentRecord.conversation_id == conversation_id)
        .order_by(Lead.id.desc())
        .limit(1)
    )


def find_lead_for_contact_in_conversation(
    session: Session,
    *,
    conversation_id: str,
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int] = None,
) -> Lead | None:
    """Find a lead for the same conversation and normalized contact details."""
    conditions = _contact_conditions(phone, email)
    if not conditions:
        return None
    statement = (
        select(Lead)
        .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
        .where(
            ConsentRecord.conversation_id == conversation_id,
            or_(*conditions),
        )
        .order_by(Lead.id.desc())
        .limit(1)
    )
    if property_id is not None:
        exact = session.scalar(
            statement.where(Lead.property_id == property_id)
        )
        if exact is not None:
            return exact
        return session.scalar(statement.where(Lead.property_id.is_(None)))
    return session.scalar(statement)


def _lead_belongs_to_conversation(
    session: Session,
    *,
    lead_id: int,
    conversation_id: str,
) -> bool:
    return (
        session.scalar(
            select(Lead.id)
            .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
            .where(
                Lead.id == lead_id,
                ConsentRecord.conversation_id == conversation_id,
            )
            .limit(1)
        )
        is not None
    )


def can_transition_lead_status(current: str, new: str) -> bool:
    """Return whether a trusted backend transition is allowed."""
    if current not in LEAD_STATUSES:
        raise InvalidLeadStatusError(f"Unknown lead status: {current!r}")
    if new not in LEAD_STATUSES:
        raise InvalidLeadStatusError(f"Unknown lead status: {new!r}")
    if current == new:
        return True
    return new in LEAD_STATUS_TRANSITIONS[current]


def update_lead_status(
    session: Session,
    *,
    lead_id: int,
    status: str,
) -> Lead:
    """Change a lead status through trusted backend/admin logic only."""
    if status not in LEAD_STATUSES:
        raise InvalidLeadStatusError(f"Unknown lead status: {status!r}")
    lead = session.get(Lead, lead_id)
    if lead is None:
        raise LeadNotFoundError(f"Lead {lead_id} was not found.")
    if not can_transition_lead_status(lead.status, status):
        raise InvalidLeadTransitionError(
            f"Cannot change lead status from {lead.status!r} to {status!r}."
        )
    lead.status = status
    session.flush()
    return lead


def find_duplicate_viewing_request(
    session: Session,
    *,
    conversation_id: str,
    property_id: int,
    phone: Optional[str],
    email: Optional[str],
) -> ViewingRequest | None:
    """Find a duplicate viewing request within the same conversation."""
    conditions = _viewing_contact_conditions(phone, email)
    if not conditions:
        return None
    statement = (
        select(ViewingRequest)
        .where(
            ViewingRequest.conversation_id == conversation_id,
            ViewingRequest.property_id == property_id,
            or_(*conditions),
        )
        .order_by(ViewingRequest.id)
        .limit(1)
    )
    return session.scalar(statement)


def create_viewing_request(
    session: Session,
    *,
    conversation_id: str,
    consent_id: int,
    property_id: int,
    name: str,
    phone: Optional[str],
    email: Optional[str],
    preferred_time_text: Optional[str],
    lead_id: Optional[int] = None,
) -> ViewingRequest:
    """Insert a requested viewing only with verified conversation consent."""
    conversation_id = conversation_id.strip()
    if not conversation_id:
        raise ValueError("conversation_id must not be blank")
    if not is_valid_contact_storage_consent(
        session,
        consent_id=consent_id,
        conversation_id=conversation_id,
    ):
        raise ConsentRequiredError(
            "A current granted contact-storage consent record for this "
            "conversation is required."
        )
    if session.get(Property, property_id) is None:
        raise PropertyNotFoundError(f"Property {property_id} was not found.")
    if find_do_not_contact_lead(session, phone=phone, email=email) is not None:
        raise DoNotContactError(
            "This contact has requested not to be contacted."
        )

    duplicate = find_duplicate_viewing_request(
        session,
        conversation_id=conversation_id,
        property_id=property_id,
        phone=phone,
        email=email,
    )
    if duplicate is not None:
        return duplicate

    ensure_conversation(session, conversation_id)
    resolved_lead_id = lead_id
    if resolved_lead_id is None:
        lead = find_lead_for_contact_in_conversation(
            session,
            conversation_id=conversation_id,
            phone=phone,
            email=email,
            property_id=property_id,
        )
        resolved_lead_id = lead.id if lead is not None else None
    elif not _lead_belongs_to_conversation(
        session,
        lead_id=resolved_lead_id,
        conversation_id=conversation_id,
    ):
        raise ValueError("lead_id does not belong to this conversation")

    request = ViewingRequest(
        conversation_id=conversation_id,
        lead_id=resolved_lead_id,
        consent_id=consent_id,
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


def can_transition_viewing_status(current: str, new: str) -> bool:
    """Return whether a trusted backend viewing transition is allowed."""
    if current not in VIEWING_STATUSES:
        raise InvalidViewingStatusError(
            f"Unknown viewing request status: {current!r}"
        )
    if new not in VIEWING_STATUSES:
        raise InvalidViewingStatusError(
            f"Unknown viewing request status: {new!r}"
        )
    if current == new:
        return True
    return new in VIEWING_STATUS_TRANSITIONS[current]


def update_viewing_request_status(
    session: Session,
    *,
    viewing_request_id: int,
    status: str,
) -> ViewingRequest:
    """Change viewing status through trusted backend/admin logic only."""
    if status not in VIEWING_STATUSES:
        raise InvalidViewingStatusError(
            f"Unknown viewing request status: {status!r}"
        )
    request = session.get(ViewingRequest, viewing_request_id)
    if request is None:
        raise ViewingRequestNotFoundError(
            f"Viewing request {viewing_request_id} was not found."
        )
    if not can_transition_viewing_status(request.status, status):
        raise InvalidViewingTransitionError(
            "Cannot change viewing request status from "
            f"{request.status!r} to {status!r}."
        )
    request.status = status
    session.flush()
    return request


def create_handoff(
    session: Session,
    *,
    conversation_id: Optional[str],
    reason: str,
    note: Optional[str],
    customer_name: Optional[str],
    phone: Optional[str],
    email: Optional[str],
    property_id: Optional[int],
    summary: dict,
    consent_id: Optional[int] = None,
    lead_id: Optional[int] = None,
) -> Handoff:
    """Insert an open handoff with a validated structured summary."""
    if reason not in HANDOFF_REASONS:
        raise ValueError(f"Unknown handoff reason: {reason!r}")
    validate_handoff_summary(summary)
    if summary.get("reason") != reason:
        raise ValueError("summary reason must match the handoff reason")

    cleaned_conversation_id = (
        conversation_id.strip() if conversation_id is not None else None
    )
    if conversation_id is not None and not cleaned_conversation_id:
        raise ValueError("conversation_id must not be blank")

    has_contact = bool(
        customer_name or phone or email or summary_has_contact(summary)
    )
    if cleaned_conversation_id is not None:
        ensure_conversation(session, cleaned_conversation_id)

    if has_contact:
        if cleaned_conversation_id is None or consent_id is None:
            raise ConsentRequiredError(
                "Contact details require a granted consent record for this "
                "conversation."
            )
        if not is_valid_contact_storage_consent(
            session,
            consent_id=consent_id,
            conversation_id=cleaned_conversation_id,
        ):
            raise ConsentRequiredError(
                "A current granted contact-storage consent record for this "
                "conversation is required."
            )
        if find_do_not_contact_lead(session, phone=phone, email=email) is not None:
            raise DoNotContactError(
                "This contact has requested not to be contacted."
            )
    elif consent_id is not None:
        if cleaned_conversation_id is None or not is_valid_contact_storage_consent(
            session,
            consent_id=consent_id,
            conversation_id=cleaned_conversation_id,
        ):
            raise ConsentRequiredError(
                "A current granted contact-storage consent record for this "
                "conversation is required."
            )

    if property_id is not None and session.get(Property, property_id) is None:
        raise PropertyNotFoundError(f"Property {property_id} was not found.")

    resolved_lead_id = lead_id
    if resolved_lead_id is None and cleaned_conversation_id is not None:
        lead = None
        if phone or email:
            lead = find_lead_for_contact_in_conversation(
                session,
                conversation_id=cleaned_conversation_id,
                phone=phone,
                email=email,
            )
        elif consent_id is not None:
            lead = find_latest_lead_for_conversation(
                session,
                conversation_id=cleaned_conversation_id,
            )
        resolved_lead_id = lead.id if lead is not None else None
    elif resolved_lead_id is not None:
        if cleaned_conversation_id is None or not _lead_belongs_to_conversation(
            session,
            lead_id=resolved_lead_id,
            conversation_id=cleaned_conversation_id,
        ):
            raise ValueError("lead_id does not belong to this conversation")

    handoff = Handoff(
        conversation_id=cleaned_conversation_id,
        lead_id=resolved_lead_id,
        consent_id=consent_id,
        reason=reason,
        note=redact_text(note) if note is not None else None,
        customer_name=customer_name,
        phone=phone,
        email=email,
        property_id=property_id,
        status="open",
        summary=summary,
    )
    session.add(handoff)
    session.flush()
    return handoff
