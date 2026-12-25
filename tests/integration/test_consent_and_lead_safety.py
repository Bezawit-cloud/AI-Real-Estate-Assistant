"""Non-destructive PostgreSQL tests for consent and lead lifecycle rules."""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.actions import (
    LEAD_CAPTURE_PURPOSE,
    ConsentRequiredError,
    DoNotContactError,
    DuplicateLeadError,
    InvalidLeadStatusError,
    InvalidLeadTransitionError,
    LeadNotFoundError,
    can_transition_lead_status,
    create_lead,
    find_do_not_contact_lead,
    find_duplicate_lead,
    find_duplicate_lead_elsewhere,
    get_granted_lead_capture_consent,
    get_latest_consent,
    is_valid_lead_capture_consent,
    record_consent,
    update_lead_status,
)
from app.db.engine import engine
from app.db.models import ConsentRecord, Lead


@pytest.fixture()
def session():
    connection = engine.connect()
    transaction = connection.begin()
    database_session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
    )
    try:
        yield database_session
    finally:
        database_session.close()
        transaction.rollback()
        connection.close()


def conversation_id(prefix: str = "conv-consent-test") -> str:
    return f"{prefix}-{uuid4().hex}"


def unique_phone() -> str:
    digits = f"9{uuid4().int % 100_000_000:08d}"
    return f"+251{digits}"


def spaced_phone(phone: str) -> str:
    digits = phone.removeprefix("+251")
    return f"+251 {digits[:2]} {digits[2:5]} {digits[5:]}"


def unique_email() -> str:
    return f"{uuid4().hex}@example.com"


def grant(
    session,
    conversation: str,
    *,
    wording: str = "I agree to be contacted about my inquiry.",
    purpose: str = LEAD_CAPTURE_PURPOSE,
):
    return record_consent(
        session,
        conversation_id=conversation,
        purpose=purpose,
        wording_shown=wording,
        granted=True,
    )


def test_consent_record_stores_exact_wording_purpose_and_timestamp(session):
    conversation = conversation_id()
    wording = "  Would you like me to share your contact details?  "

    consent = record_consent(
        session,
        conversation_id=conversation,
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=wording,
        granted=True,
    )
    session.refresh(consent)

    assert consent.conversation_id == conversation
    assert consent.purpose == LEAD_CAPTURE_PURPOSE
    assert consent.wording_shown == wording
    assert consent.granted is True
    assert consent.created_at is not None


def test_consent_refusal_is_append_only_and_revokes_previous_grant(session):
    conversation = conversation_id()
    granted = grant(session, conversation)
    refused = record_consent(
        session,
        conversation_id=conversation,
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown="Do you consent to sharing your contact details?",
        granted=False,
    )

    latest = get_latest_consent(
        session,
        conversation_id=conversation,
        purpose=LEAD_CAPTURE_PURPOSE,
    )
    assert latest is not None
    assert latest.id == refused.id
    assert latest.granted is False
    assert get_granted_lead_capture_consent(session, conversation) is None
    assert (
        is_valid_lead_capture_consent(
            session,
            consent_id=granted.id,
            conversation_id=conversation,
        )
        is False
    )
    assert (
        session.scalar(
            select(func.count())
            .select_from(ConsentRecord)
            .where(ConsentRecord.conversation_id == conversation)
        )
        == 2
    )

    with pytest.raises(ConsentRequiredError):
        create_lead(
            session,
            consent_id=granted.id,
            conversation_id=conversation,
            name="Abebe",
            phone="+251911234567",
            email=None,
            property_id=None,
        )


def test_lead_creation_after_current_granted_consent(session):
    conversation = conversation_id()
    consent = grant(session, conversation)
    phone = unique_phone()
    email = unique_email()

    lead = create_lead(
        session,
        consent_id=consent.id,
        conversation_id=conversation,
        name="Abebe Tesfaye",
        phone=phone,
        email=email,
        property_id=None,
    )

    assert lead.id is not None
    assert lead.consent_id == consent.id
    assert lead.status == "new"
    assert lead.phone == phone
    assert lead.email == email


def test_invalid_mismatched_and_legacy_consent_cannot_create_lead(session):
    conversation = conversation_id()
    marketing = grant(session, conversation, purpose="marketing")
    other_conversation = grant(session, conversation_id("conv-other"))
    legacy = ConsentRecord(
        conversation_id=None,
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown="Legacy consent wording.",
        granted=True,
    )
    session.add(legacy)
    session.flush()
    blocked_name = f"No Consent {uuid4().hex}"
    phone = unique_phone()

    for consent_id, target_conversation in (
        (999_999_999, conversation),
        (marketing.id, conversation),
        (other_conversation.id, conversation),
        (legacy.id, conversation),
    ):
        with pytest.raises(ConsentRequiredError):
            create_lead(
                session,
                consent_id=consent_id,
                conversation_id=target_conversation,
                name=blocked_name,
                phone=phone,
                email=None,
                property_id=None,
            )

    assert (
        session.scalar(
            select(func.count())
            .select_from(Lead)
            .where(Lead.name == blocked_name)
        )
        == 0
    )


def test_do_not_contact_blocks_new_leads_with_normalized_contact(session):
    phone = unique_phone()
    first_conversation = conversation_id("conv-dnc-first")
    first_consent = grant(session, first_conversation)
    first_lead = create_lead(
        session,
        consent_id=first_consent.id,
        conversation_id=first_conversation,
        name="Abebe",
        phone=spaced_phone(phone),
        email=None,
        property_id=None,
    )
    update_lead_status(session, lead_id=first_lead.id, status="do_not_contact")

    blocked = find_do_not_contact_lead(
        session,
        phone=phone,
        email=None,
    )
    assert blocked is not None
    assert blocked.id == first_lead.id

    second_conversation = conversation_id("conv-dnc-second")
    second_consent = grant(session, second_conversation)
    with pytest.raises(DoNotContactError):
        create_lead(
            session,
            consent_id=second_consent.id,
            conversation_id=second_conversation,
            name="Abebe Again",
            phone=phone,
            email=None,
            property_id=None,
        )

    email = unique_email()
    email_conversation = conversation_id("conv-dnc-email")
    email_consent = grant(session, email_conversation)
    email_lead = create_lead(
        session,
        consent_id=email_consent.id,
        conversation_id=email_conversation,
        name="Hanna",
        phone=None,
        email=email.upper(),
        property_id=None,
    )
    update_lead_status(session, lead_id=email_lead.id, status="do_not_contact")

    target_conversation = conversation_id("conv-dnc-target")
    target_consent = grant(session, target_conversation)
    with pytest.raises(DoNotContactError):
        create_lead(
            session,
            consent_id=target_consent.id,
            conversation_id=target_conversation,
            name="Hanna Again",
            phone=None,
            email=email,
            property_id=None,
        )


def test_duplicate_lead_detection_is_scoped_and_blocks_cross_conversation(
    session,
):
    phone = unique_phone()
    first_conversation = conversation_id("conv-dup-first")
    first_consent = grant(session, first_conversation)
    lead = create_lead(
        session,
        consent_id=first_consent.id,
        conversation_id=first_conversation,
        name="Abebe",
        phone=phone,
        email=None,
        property_id=None,
    )
    other_conversation = conversation_id("conv-dup-other")

    assert (
        find_duplicate_lead(
            session,
            phone=phone,
            email=None,
            property_id=None,
            conversation_id=first_conversation,
        )
        == lead
    )
    assert (
        find_duplicate_lead(
            session,
            phone=phone,
            email=None,
            property_id=None,
            conversation_id=other_conversation,
        )
        is None
    )
    assert (
        find_duplicate_lead_elsewhere(
            session,
            phone=phone,
            email=None,
            property_id=None,
            conversation_id=other_conversation,
        )
        == lead
    )

    second_conversation = conversation_id("conv-dup-second")
    second_consent = grant(session, second_conversation)
    with pytest.raises(DuplicateLeadError):
        create_lead(
            session,
            consent_id=second_consent.id,
            conversation_id=second_conversation,
            name="Abebe",
            phone=phone,
            email=None,
            property_id=None,
        )

    with pytest.raises(DuplicateLeadError):
        create_lead(
            session,
            consent_id=first_consent.id,
            conversation_id=first_conversation,
            name="Abebe",
            phone=phone,
            email=None,
            property_id=None,
        )


def test_lead_status_transitions_follow_trusted_lifecycle(session):
    conversation = conversation_id("conv-lifecycle")
    consent = grant(session, conversation)
    lead = create_lead(
        session,
        consent_id=consent.id,
        conversation_id=conversation,
        name="Abebe",
        phone=unique_phone(),
        email=None,
        property_id=None,
    )

    assert (
        update_lead_status(
            session,
            lead_id=lead.id,
            status="contacted",
        ).status
        == "contacted"
    )
    assert (
        update_lead_status(
            session,
            lead_id=lead.id,
            status="qualified",
        ).status
        == "qualified"
    )
    assert (
        update_lead_status(
            session,
            lead_id=lead.id,
            status="closed",
        ).status
        == "closed"
    )
    assert (
        update_lead_status(
            session,
            lead_id=lead.id,
            status="do_not_contact",
        ).status
        == "do_not_contact"
    )

    with pytest.raises(InvalidLeadTransitionError):
        update_lead_status(session, lead_id=lead.id, status="closed")

    assert can_transition_lead_status("new", "qualified") is True
    assert can_transition_lead_status("new", "new") is True
    assert can_transition_lead_status("do_not_contact", "new") is False


def test_lead_status_update_rejects_unknown_status_and_missing_lead(session):
    conversation = conversation_id("conv-status-errors")
    consent = grant(session, conversation)
    lead = create_lead(
        session,
        consent_id=consent.id,
        conversation_id=conversation,
        name="Abebe",
        phone=unique_phone(),
        email=None,
        property_id=None,
    )

    with pytest.raises(InvalidLeadStatusError):
        update_lead_status(session, lead_id=lead.id, status="pending")

    missing_id = (session.scalar(select(func.max(Lead.id))) or 0) + 1_000_000
    with pytest.raises(LeadNotFoundError):
        update_lead_status(session, lead_id=missing_id, status="contacted")
