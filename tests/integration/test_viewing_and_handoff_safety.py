"""Non-destructive PostgreSQL tests for viewing requests and handoffs."""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.action_tools import (
    CREATE_VIEWING_REQUEST_TOOL,
    HANDOFF_TO_AGENT_TOOL,
    build_action_tool_registry,
)
from app.agent.runtime import run_agent
from app.agent.tools import ToolContext
from app.db.actions import (
    CONTACT_STORAGE_PURPOSE,
    LEAD_CAPTURE_PURPOSE,
    ConsentRequiredError,
    DoNotContactError,
    InvalidViewingStatusError,
    InvalidViewingTransitionError,
    PropertyNotFoundError,
    ViewingRequestNotFoundError,
    create_handoff,
    create_lead,
    create_viewing_request,
    get_latest_granted_contact_storage_consent,
    is_valid_contact_storage_consent,
    record_consent,
    update_lead_status,
    update_viewing_request_status,
)
from app.db.engine import engine
from app.db.models import ConsentRecord, Handoff, Lead, Property, ViewingRequest
from app.handoff import build_handoff_summary
from app.llm.client import ToolCall
from app.llm.fake import FakeLLMClient


@pytest.fixture()
def rollback_connection():
    connection = engine.connect()
    transaction = connection.begin()
    try:
        yield connection
    finally:
        transaction.rollback()
        connection.close()


@pytest.fixture()
def session_factory(rollback_connection):
    return sessionmaker(
        bind=rollback_connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )


@pytest.fixture()
def session(session_factory):
    database_session = session_factory()
    try:
        yield database_session
    finally:
        database_session.close()


def conversation_id(prefix: str = "conv-viewing-handoff") -> str:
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
    purpose: str = LEAD_CAPTURE_PURPOSE,
    granted: bool = True,
):
    return record_consent(
        session,
        conversation_id=conversation,
        purpose=purpose,
        wording_shown="I agree to be contacted about my inquiry.",
        granted=granted,
    )


def property_id(session) -> int:
    value = session.scalar(select(func.min(Property.id)))
    assert value is not None
    return value


def summary_for(
    reason: str,
    *,
    contact: dict | None = None,
    note: str | None = None,
) -> dict:
    return build_handoff_summary(
        reason=reason,
        preferences=None,
        properties_discussed=[],
        contact_details=contact,
        note=note,
    )


def test_viewing_creation_links_conversation_consent_and_lead(session):
    conversation = conversation_id("conv-viewing-create")
    consent = grant(session, conversation)
    phone = unique_phone()
    prop_id = property_id(session)
    lead = create_lead(
        session,
        consent_id=consent.id,
        conversation_id=conversation,
        name="Abebe Tesfaye",
        phone=phone,
        email=None,
        property_id=prop_id,
    )

    request = create_viewing_request(
        session,
        conversation_id=conversation,
        consent_id=consent.id,
        property_id=prop_id,
        name="Abebe Tesfaye",
        phone=spaced_phone(phone),
        email=None,
        preferred_time_text="Saturday morning",
    )

    assert request.id is not None
    assert request.conversation_id == conversation
    assert request.consent_id == consent.id
    assert request.lead_id == lead.id
    assert request.property_id == prop_id
    assert request.status == "requested"
    assert request.preferred_time_text == "Saturday morning"


@pytest.mark.parametrize(
    "consent_mode",
    [
        "unknown",
        "legacy",
        "other_conversation",
        "wrong_purpose",
        "refused",
    ],
)
def test_viewing_creation_requires_current_conversation_consent(
    session,
    consent_mode,
):
    conversation = conversation_id("conv-viewing-auth")
    phone = unique_phone()
    prop_id = property_id(session)

    if consent_mode == "unknown":
        consent_id = 999_999_999
    elif consent_mode == "legacy":
        legacy = ConsentRecord(
            conversation_id=None,
            purpose=LEAD_CAPTURE_PURPOSE,
            wording_shown="Legacy consent wording.",
            granted=True,
        )
        session.add(legacy)
        session.flush()
        consent_id = legacy.id
    elif consent_mode == "other_conversation":
        other = grant(session, conversation_id("conv-other-consent"))
        consent_id = other.id
    elif consent_mode == "wrong_purpose":
        marketing = grant(
            session,
            conversation,
            purpose="marketing",
        )
        consent_id = marketing.id
    else:
        earlier = grant(session, conversation)
        grant(session, conversation, granted=False)
        consent_id = earlier.id

    with pytest.raises(ConsentRequiredError):
        create_viewing_request(
            session,
            conversation_id=conversation,
            consent_id=consent_id,
            property_id=prop_id,
            name="Abebe",
            phone=phone,
            email=None,
            preferred_time_text=None,
        )

    assert (
        session.scalar(
            select(func.count())
            .select_from(ViewingRequest)
            .where(ViewingRequest.conversation_id == conversation)
        )
        == 0
    )


def test_latest_contact_storage_refusal_supersedes_cross_purpose_grant(
    session,
):
    conversation = conversation_id("conv-storage-refusal")
    lead_grant = grant(session, conversation, purpose=LEAD_CAPTURE_PURPOSE)
    storage_grant = grant(
        session,
        conversation,
        purpose=CONTACT_STORAGE_PURPOSE,
    )
    assert (
        is_valid_contact_storage_consent(
            session,
            consent_id=storage_grant.id,
            conversation_id=conversation,
        )
        is True
    )
    refusal = grant(session, conversation, granted=False)

    assert (
        is_valid_contact_storage_consent(
            session,
            consent_id=lead_grant.id,
            conversation_id=conversation,
        )
        is False
    )
    assert (
        is_valid_contact_storage_consent(
            session,
            consent_id=storage_grant.id,
            conversation_id=conversation,
        )
        is False
    )
    assert (
        is_valid_contact_storage_consent(
            session,
            consent_id=refusal.id,
            conversation_id=conversation,
        )
        is False
    )
    assert (
        get_latest_granted_contact_storage_consent(session, conversation)
        is None
    )


def test_viewing_tool_requires_verified_consent_not_flag(session, session_factory):
    conversation = conversation_id("conv-viewing-tool-auth")
    consent = grant(session, conversation)
    prop_id = property_id(session)
    registry = build_action_tool_registry(
        session_factory=session_factory,
    )

    denied = registry.execute(
        ToolCall(
            id="call-viewing-denied",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={
                "property_id": prop_id,
                "name": "Abebe",
                "phone": unique_phone(),
            },
        ),
        context=ToolContext(contact_storage_authorized=True),
    )
    assert denied.result["status"] == "error"
    assert denied.result["error"]["code"] == "contact_not_authorized"

    invalid = registry.execute(
        ToolCall(
            id="call-viewing-invalid",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={
                "property_id": prop_id,
                "name": "Abebe",
                "phone": unique_phone(),
            },
        ),
        context=ToolContext(
            conversation_id=conversation,
            consent_id=consent.id,
            contact_storage_authorized=False,
        ),
    )

    assert invalid.result["status"] == "ok"
    assert invalid.result["data"]["status"] == "requested"


def test_viewing_tool_rejects_model_supplied_trusted_fields(session, session_factory):
    conversation = conversation_id("conv-viewing-extra")
    consent = grant(session, conversation)
    prop_id = property_id(session)
    registry = build_action_tool_registry(
        session_factory=session_factory,
    )

    for extra in (
        {"status": "confirmed"},
        {"consent_id": consent.id},
        {"conversation_id": conversation},
        {"contact_storage_authorized": True},
    ):
        arguments = {
            "property_id": prop_id,
            "name": "Abebe",
            "phone": unique_phone(),
            **extra,
        }
        result = registry.execute(
            ToolCall(
                id="call-viewing-extra",
                name=CREATE_VIEWING_REQUEST_TOOL,
                arguments=arguments,
            ),
            context=ToolContext(
                conversation_id=conversation,
                consent_id=consent.id,
            ),
        )
        assert result.result["status"] == "error"
        assert result.result["error"]["code"] == "invalid_arguments"


def test_viewing_duplicate_is_protected_within_conversation(session, session_factory):
    conversation = conversation_id("conv-viewing-duplicate")
    consent = grant(session, conversation)
    prop_id = property_id(session)
    phone = unique_phone()
    registry = build_action_tool_registry(
        session_factory=session_factory,
    )
    context = ToolContext(
        conversation_id=conversation,
        consent_id=consent.id,
    )
    arguments = {
        "property_id": prop_id,
        "name": "Abebe",
        "phone": phone,
    }

    first = registry.execute(
        ToolCall(
            id="call-viewing-first",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments=arguments,
        ),
        context=context,
    )
    second = registry.execute(
        ToolCall(
            id="call-viewing-second",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={**arguments, "phone": spaced_phone(phone)},
        ),
        context=context,
    )

    assert first.result["status"] == "ok"
    assert first.result["data"]["duplicate"] is False
    assert second.result["status"] == "ok"
    assert second.result["data"]["duplicate"] is True
    assert (
        second.result["data"]["viewing_request_id"]
        == first.result["data"]["viewing_request_id"]
    )
    assert (
        session.scalar(
            select(func.count())
            .select_from(ViewingRequest)
            .where(ViewingRequest.conversation_id == conversation)
        )
        == 1
    )


def test_viewing_duplicate_protection_is_isolated_by_conversation(session):
    prop_id = property_id(session)
    phone = unique_phone()
    first_conversation = conversation_id("conv-viewing-iso-one")
    second_conversation = conversation_id("conv-viewing-iso-two")
    first_consent = grant(session, first_conversation)
    second_consent = grant(session, second_conversation)

    first = create_viewing_request(
        session,
        conversation_id=first_conversation,
        consent_id=first_consent.id,
        property_id=prop_id,
        name="Abebe",
        phone=phone,
        email=None,
        preferred_time_text=None,
    )
    second = create_viewing_request(
        session,
        conversation_id=second_conversation,
        consent_id=second_consent.id,
        property_id=prop_id,
        name="Abebe",
        phone=phone,
        email=None,
        preferred_time_text=None,
    )

    assert first.id != second.id
    assert first.conversation_id == first_conversation
    assert second.conversation_id == second_conversation
    assert first.consent_id == first_consent.id
    assert second.consent_id == second_consent.id


def test_viewing_status_changes_are_trusted_backend_only(session):
    conversation = conversation_id("conv-viewing-status")
    consent = grant(session, conversation)
    prop_id = property_id(session)
    request = create_viewing_request(
        session,
        conversation_id=conversation,
        consent_id=consent.id,
        property_id=prop_id,
        name="Abebe",
        phone=unique_phone(),
        email=None,
        preferred_time_text=None,
    )

    confirmed = update_viewing_request_status(
        session,
        viewing_request_id=request.id,
        status="confirmed",
    )
    assert confirmed.status == "confirmed"
    with pytest.raises(InvalidViewingTransitionError):
        update_viewing_request_status(
            session,
            viewing_request_id=request.id,
            status="declined",
        )
    with pytest.raises(InvalidViewingStatusError):
        update_viewing_request_status(
            session,
            viewing_request_id=request.id,
            status="booked",
        )
    with pytest.raises(ViewingRequestNotFoundError):
        update_viewing_request_status(
            session,
            viewing_request_id=999_999_999,
            status="confirmed",
        )


def test_viewing_decline_transition_and_model_status_rejection(session, session_factory):
    conversation = conversation_id("conv-viewing-decline")
    consent = grant(session, conversation)
    prop_id = property_id(session)
    request = create_viewing_request(
        session,
        conversation_id=conversation,
        consent_id=consent.id,
        property_id=prop_id,
        name="Abebe",
        phone=unique_phone(),
        email=None,
        preferred_time_text=None,
    )

    declined = update_viewing_request_status(
        session,
        viewing_request_id=request.id,
        status="declined",
    )
    assert declined.status == "declined"
    with pytest.raises(InvalidViewingTransitionError):
        update_viewing_request_status(
            session,
            viewing_request_id=request.id,
            status="confirmed",
        )

    registry = build_action_tool_registry(
        session_factory=session_factory,
    )
    result = registry.execute(
        ToolCall(
            id="call-viewing-status",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={
                "property_id": prop_id,
                "name": "Hanna",
                "phone": unique_phone(),
                "status": "confirmed",
            },
        ),
        context=ToolContext(
            conversation_id=conversation,
            consent_id=consent.id,
        ),
    )
    assert result.result["status"] == "error"
    assert result.result["error"]["code"] == "invalid_arguments"


def test_viewing_rejects_unknown_property_dnc_and_foreign_lead(session):
    conversation = conversation_id("conv-viewing-guards")
    consent = grant(session, conversation)
    prop_id = property_id(session)
    phone = unique_phone()

    with pytest.raises(PropertyNotFoundError):
        create_viewing_request(
            session,
            conversation_id=conversation,
            consent_id=consent.id,
            property_id=999_999_999,
            name="Abebe",
            phone=phone,
            email=None,
            preferred_time_text=None,
        )

    other_conversation = conversation_id("conv-viewing-guards-other")
    other_consent = grant(session, other_conversation)
    foreign_lead = create_lead(
        session,
        consent_id=other_consent.id,
        conversation_id=other_conversation,
        name="Hanna",
        phone=unique_phone(),
        email=None,
        property_id=None,
    )
    with pytest.raises(ValueError):
        create_viewing_request(
            session,
            conversation_id=conversation,
            consent_id=consent.id,
            property_id=prop_id,
            name="Hanna",
            phone=unique_phone(),
            email=None,
            preferred_time_text=None,
            lead_id=foreign_lead.id,
        )

    dnc_lead = create_lead(
        session,
        consent_id=consent.id,
        conversation_id=conversation,
        name="Abebe",
        phone=phone,
        email=None,
        property_id=None,
    )
    update_lead_status(
        session,
        lead_id=dnc_lead.id,
        status="do_not_contact",
    )
    with pytest.raises(DoNotContactError):
        create_viewing_request(
            session,
            conversation_id=conversation,
            consent_id=consent.id,
            property_id=prop_id,
            name="Abebe",
            phone=spaced_phone(phone),
            email=None,
            preferred_time_text=None,
        )


def test_handoff_without_contact_persists_open_with_structured_summary(session):
    conversation = conversation_id("conv-handoff-open")
    summary = summary_for("complaint", note="Customer was unhappy.")

    handoff = create_handoff(
        session,
        conversation_id=conversation,
        reason="complaint",
        note="Customer was unhappy.",
        customer_name=None,
        phone=None,
        email=None,
        property_id=None,
        summary=summary,
    )
    session.refresh(handoff)

    assert handoff.id is not None
    assert handoff.conversation_id == conversation
    assert handoff.consent_id is None
    assert handoff.lead_id is None
    assert handoff.status == "open"
    assert handoff.customer_name is None
    assert handoff.phone is None
    assert handoff.email is None
    assert handoff.summary["reason"] == "complaint"
    assert handoff.summary["contact_details"] is None
    assert handoff.summary["saved_preferences"] == {}
    assert handoff.summary["suggested_next_action"]


@pytest.mark.parametrize(
    "consent_mode",
    [
        "missing",
        "legacy",
        "other_conversation",
        "wrong_purpose",
        "refused",
    ],
)
def test_handoff_contact_requires_current_conversation_consent(
    session,
    consent_mode,
):
    conversation = conversation_id("conv-handoff-auth")
    phone = unique_phone()
    name = f"Abebe {uuid4().hex[:8]}"
    contact = {"name": name, "phone": phone, "email": None}

    if consent_mode == "missing":
        consent_id = None
    elif consent_mode == "legacy":
        legacy = ConsentRecord(
            conversation_id=None,
            purpose=LEAD_CAPTURE_PURPOSE,
            wording_shown="Legacy consent wording.",
            granted=True,
        )
        session.add(legacy)
        session.flush()
        consent_id = legacy.id
    elif consent_mode == "other_conversation":
        consent_id = grant(
            session,
            conversation_id("conv-handoff-other"),
        ).id
    elif consent_mode == "wrong_purpose":
        consent_id = grant(
            session,
            conversation,
            purpose="marketing",
        ).id
    else:
        earlier = grant(session, conversation)
        grant(session, conversation, granted=False)
        consent_id = earlier.id

    with pytest.raises(ConsentRequiredError):
        create_handoff(
            session,
            conversation_id=conversation,
            reason="explicit_human_request",
            note=None,
            customer_name=name,
            phone=phone,
            email=None,
            property_id=None,
            summary=summary_for("explicit_human_request", contact=contact),
            consent_id=consent_id,
        )

    assert (
        session.scalar(
            select(func.count())
            .select_from(Handoff)
            .where(Handoff.customer_name == name)
        )
        == 0
    )


def test_handoff_with_consented_contact_links_lead_and_redacts_note(session):
    conversation = conversation_id("conv-handoff-contact")
    consent = grant(session, conversation)
    phone = unique_phone()
    email = unique_email()
    property_id_value = property_id(session)
    lead = create_lead(
        session,
        consent_id=consent.id,
        conversation_id=conversation,
        name="Abebe",
        phone=phone,
        email=email,
        property_id=property_id_value,
    )
    summary = summary_for(
        "explicit_human_request",
        contact={"name": "Abebe", "phone": phone, "email": email},
        note=f"Call {phone} or {email}.",
    )

    handoff = create_handoff(
        session,
        conversation_id=conversation,
        reason="explicit_human_request",
        note=f"Call {phone} or {email}.",
        customer_name="Abebe",
        phone=phone,
        email=email,
        property_id=property_id_value,
        summary=summary,
        consent_id=consent.id,
    )
    session.refresh(handoff)

    assert handoff.status == "open"
    assert handoff.conversation_id == conversation
    assert handoff.consent_id == consent.id
    assert handoff.lead_id == lead.id
    assert handoff.customer_name == "Abebe"
    assert handoff.phone == phone
    assert handoff.email == email
    assert handoff.summary["contact_details"] == {
        "name": "Abebe",
        "phone": phone,
        "email": email,
    }
    assert phone not in handoff.note
    assert email not in handoff.note


def test_handoff_without_contact_works_after_consent_refusal(session):
    conversation = conversation_id("conv-handoff-refused-no-contact")
    grant(session, conversation)
    grant(session, conversation, granted=False)

    handoff = create_handoff(
        session,
        conversation_id=conversation,
        reason="legal_or_financial_advice",
        note=None,
        customer_name=None,
        phone=None,
        email=None,
        property_id=None,
        summary=summary_for("legal_or_financial_advice"),
    )

    assert handoff.status == "open"
    assert handoff.consent_id is None
    assert handoff.summary["contact_details"] is None


def test_handoff_validates_reason_summary_property_and_links(session):
    conversation = conversation_id("conv-handoff-validation")
    consent = grant(session, conversation)
    other_conversation = conversation_id("conv-handoff-validation-other")
    other_consent = grant(session, other_conversation)
    other_lead = create_lead(
        session,
        consent_id=other_consent.id,
        conversation_id=other_conversation,
        name="Hanna",
        phone=unique_phone(),
        email=None,
        property_id=None,
    )

    with pytest.raises(ValueError):
        create_handoff(
            session,
            conversation_id=conversation,
            reason="unknown",
            note=None,
            customer_name=None,
            phone=None,
            email=None,
            property_id=None,
            summary=summary_for("complaint"),
        )
    with pytest.raises(ValueError):
        create_handoff(
            session,
            conversation_id=conversation,
            reason="complaint",
            note=None,
            customer_name=None,
            phone=None,
            email=None,
            property_id=None,
            summary={"reason": "complaint"},
        )
    with pytest.raises(ValueError):
        create_handoff(
            session,
            conversation_id=conversation,
            reason="complaint",
            note=None,
            customer_name=None,
            phone=None,
            email=None,
            property_id=None,
            summary=summary_for("unanswerable"),
        )
    with pytest.raises(ValueError):
        create_handoff(
            session,
            conversation_id="   ",
            reason="complaint",
            note=None,
            customer_name=None,
            phone=None,
            email=None,
            property_id=None,
            summary=summary_for("complaint"),
        )
    with pytest.raises(PropertyNotFoundError):
        create_handoff(
            session,
            conversation_id=conversation,
            reason="complaint",
            note=None,
            customer_name=None,
            phone=None,
            email=None,
            property_id=999_999_999,
            summary=summary_for("complaint"),
        )
    with pytest.raises(ValueError):
        create_handoff(
            session,
            conversation_id=conversation,
            reason="complaint",
            note=None,
            customer_name=None,
            phone=None,
            email=None,
            property_id=None,
            summary=summary_for("complaint"),
            consent_id=consent.id,
            lead_id=other_lead.id,
        )


def test_handoff_tool_requires_consent_for_contact_and_ignores_flag(session, session_factory):
    conversation = conversation_id("conv-handoff-tool-auth")
    consent = grant(session, conversation)
    phone = unique_phone()
    registry = build_action_tool_registry(
        session_factory=session_factory,
    )

    denied = registry.execute(
        ToolCall(
            id="call-handoff-denied",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={
                "reason": "explicit_human_request",
                "customer_name": "Abebe",
                "phone": phone,
            },
        ),
        context=ToolContext(contact_storage_authorized=True),
    )
    assert denied.result["status"] == "error"
    assert denied.result["error"]["code"] == "contact_not_authorized"
    assert (
        session.scalar(
            select(func.count())
            .select_from(Handoff)
            .where(Handoff.conversation_id == conversation)
        )
        == 0
    )

    allowed = registry.execute(
        ToolCall(
            id="call-handoff-allowed",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={
                "reason": "explicit_human_request",
                "customer_name": "Abebe",
                "phone": phone,
                "note": "Please call me.",
            },
        ),
        context=ToolContext(
            conversation_id=conversation,
            consent_id=consent.id,
        ),
    )
    assert allowed.result["status"] == "ok"
    assert allowed.result["data"]["status"] == "open"
    handoff = session.get(
        Handoff,
        allowed.result["data"]["handoff_id"],
    )
    assert handoff is not None
    assert handoff.status == "open"
    assert handoff.consent_id == consent.id
    assert handoff.summary["reason"] == "explicit_human_request"
    assert handoff.summary["contact_details"]["phone"] == phone


def test_handoff_tool_rejects_model_trusted_fields_and_dnc(session, session_factory):
    conversation = conversation_id("conv-handoff-tool-extra")
    consent = grant(session, conversation)
    phone = unique_phone()
    registry = build_action_tool_registry(
        session_factory=session_factory,
    )
    context = ToolContext(
        conversation_id=conversation,
        consent_id=consent.id,
    )

    for extra in (
        {"status": "closed"},
        {"consent_id": consent.id},
        {"conversation_id": conversation},
        {"summary": {"reason": "complaint"}},
    ):
        result = registry.execute(
            ToolCall(
                id="call-handoff-extra",
                name=HANDOFF_TO_AGENT_TOOL,
                arguments={"reason": "complaint", **extra},
            ),
            context=context,
        )
        assert result.result["status"] == "error"
        assert result.result["error"]["code"] == "invalid_arguments"

    lead = create_lead(
        session,
        consent_id=consent.id,
        conversation_id=conversation,
        name="Abebe",
        phone=phone,
        email=None,
        property_id=None,
    )
    update_lead_status(
        session,
        lead_id=lead.id,
        status="do_not_contact",
    )
    blocked = registry.execute(
        ToolCall(
            id="call-handoff-dnc",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={
                "reason": "explicit_human_request",
                "customer_name": "Abebe",
                "phone": spaced_phone(phone),
            },
        ),
        context=context,
    )
    assert blocked.result["status"] == "error"
    assert blocked.result["error"]["code"] == "do_not_contact"


def test_runtime_escalation_persists_open_handoff_without_consent(
    rollback_connection,
    session_factory,
):
    conversation = conversation_id("conv-runtime-escalation")

    result = run_agent(
        conversation,
        "I want to file a complaint about the service.",
        client=FakeLLMClient([]),
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    with Session(
        bind=rollback_connection,
        join_transaction_mode="create_savepoint",
    ) as check_session:
        handoff = check_session.scalar(
            select(Handoff).where(Handoff.conversation_id == conversation)
        )
        assert handoff is not None
        assert handoff.status == "open"
        assert handoff.reason == "complaint"
        assert handoff.customer_name is None
        assert handoff.phone is None
        assert handoff.consent_id is None
        assert handoff.summary["reason"] == "complaint"
        assert handoff.summary["contact_details"] is None
        assert handoff.summary["suggested_next_action"]
