"""Non-destructive two-customer isolation test for the Week 5 workflow."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.agent.runtime import run_agent
from app.audit import (
    build_conversation_audit,
    list_conversation_summaries,
)
from app.consent import LEAD_CONSENT_REQUEST_WORDING
from app.db.actions import (
    find_lead_for_contact_in_conversation,
    find_latest_lead_for_conversation,
    is_valid_contact_storage_consent,
    is_valid_lead_capture_consent,
)
from app.db.engine import engine
from app.db.models import (
    Area,
    ConsentRecord,
    ConversationMessage,
    Handoff,
    Lead,
    Property,
    ViewingRequest,
)
from app.db.preferences import load_preferences
from app.llm.client import LLMResponse, ToolCall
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


def conversation_id(prefix: str) -> str:
    return f"conv-week5-isolation-{prefix}-{uuid4().hex}"


def unique_phone() -> str:
    return f"+2519{uuid4().int % 100_000_000:08d}"


def unique_email() -> str:
    return f"{uuid4().hex}@example.com"


def text_response(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="fake-model")


def tool_response(
    *calls: tuple[str, dict],
    content: str = "",
) -> LLMResponse:
    return LLMResponse(
        content=content,
        model="fake-model",
        tool_calls=[
            ToolCall(
                id=f"call-{index}",
                name=name,
                arguments=arguments,
            )
            for index, (name, arguments) in enumerate(calls, start=1)
        ],
    )


def run_turn(session_factory, conversation: str, message: str, outcomes):
    fake = FakeLLMClient(outcomes)
    result = run_agent(
        conversation,
        message,
        client=fake,
        session_factory=session_factory,
    )
    return result, len(fake.requests)


def run_customer_journey(
    session_factory,
    *,
    conversation: str,
    prefs_message: str,
    name: str,
    phone: str,
    email: str,
    prop_id: int,
    preferred_time: str,
) -> None:
    result, _ = run_turn(
        session_factory,
        conversation,
        (
            f"{prefs_message} My name is {name} and my phone is {phone}. "
            "Please save my details."
        ),
        [
            tool_response(
                (
                    "save_customer_lead",
                    {"name": name, "phone": phone, "email": email},
                )
            ),
            text_response("Your details were saved."),
        ],
    )
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING

    result, _ = run_turn(
        session_factory,
        conversation,
        "Yes, I agree.",
        [
            tool_response(
                (
                    "save_customer_lead",
                    {"name": name, "phone": phone, "email": email},
                ),
                (
                    "get_property_details",
                    {"property_id": prop_id},
                ),
            ),
            text_response("Your contact details were saved."),
        ],
    )
    assert result.reply == "Your contact details were saved."

    result, _ = run_turn(
        session_factory,
        conversation,
        (
            f"I want to view property {prop_id} on {preferred_time}. "
            f"My name is {name} and my phone is {phone}."
        ),
        [
            tool_response(
                (
                    "create_viewing_request",
                    {
                        "property_id": prop_id,
                        "name": name,
                        "phone": phone,
                        "email": email,
                        "preferred_time_text": preferred_time,
                    },
                )
            ),
            text_response(
                "Your viewing request has been submitted. The agency will "
                "contact you to confirm."
            ),
        ],
    )
    assert "confirmed" not in result.reply.lower()

    result, calls = run_turn(
        session_factory,
        conversation,
        "I need a human.",
        [],
    )
    assert calls == 0
    assert result.outcome == "completed"


def test_two_customers_never_share_preferences_messages_or_action_records(
    session_factory,
    session,
):
    prop_a = session.scalar(
        select(Property.id)
        .join(Area, Property.area_id == Area.id)
        .where(Area.name == "Bole")
        .order_by(Property.id)
        .limit(1)
    )
    prop_b = session.scalar(
        select(Property.id)
        .join(Area, Property.area_id == Area.id)
        .where(Area.name == "Yeka")
        .order_by(Property.id)
        .limit(1)
    )
    assert prop_a is not None and prop_b is not None

    conversation_a = conversation_id("a")
    conversation_b = conversation_id("b")
    name_a = "Abebe Tesfaye"
    name_b = "Hanna Bekele"
    phone_a = unique_phone()
    phone_b = unique_phone()
    email_a = unique_email()
    email_b = unique_email()

    run_customer_journey(
        session_factory,
        conversation=conversation_a,
        prefs_message=(
            "Find a rental apartment in Bole under 60,000 ETB with 2 bedrooms."
        ),
        name=name_a,
        phone=phone_a,
        email=email_a,
        prop_id=prop_a,
        preferred_time="Saturday morning",
    )
    run_customer_journey(
        session_factory,
        conversation=conversation_b,
        prefs_message=(
            "Find a house for sale in Yeka above 30,000,000 ETB."
        ),
        name=name_b,
        phone=phone_b,
        email=email_b,
        prop_id=prop_b,
        preferred_time="Sunday afternoon",
    )
    session.expire_all()

    # Preferences and messages remain per conversation.
    prefs_a = load_preferences(session, conversation_a)
    prefs_b = load_preferences(session, conversation_b)
    assert prefs_a.area == "Bole"
    assert prefs_a.listing_type == "rent"
    assert prefs_a.property_type == "apartment"
    assert prefs_a.bedrooms == 2
    assert prefs_a.max_budget_etb == 60_000
    assert prefs_a.min_budget_etb is None
    assert prefs_b.area == "Yeka"
    assert prefs_b.listing_type == "sale"
    assert prefs_b.property_type == "house"
    assert prefs_b.min_budget_etb == 30_000_000
    assert prefs_b.max_budget_etb is None

    def conversation_text(conversation: str) -> str:
        rows = session.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation)
            .order_by(ConversationMessage.id)
        ).all()
        return json.dumps(
            [row.payload for row in rows],
            ensure_ascii=False,
            sort_keys=True,
        )

    text_a = conversation_text(conversation_a)
    text_b = conversation_text(conversation_b)
    assert "Bole" in text_a
    assert "Yeka" not in text_a
    assert name_a in text_a
    assert phone_a in text_a
    assert name_b not in text_a
    assert phone_b not in text_a
    assert email_b not in text_a

    assert "Yeka" in text_b
    assert "Bole" not in text_b
    assert name_b in text_b
    assert phone_b in text_b
    assert name_a not in text_b
    assert phone_a not in text_b
    assert email_a not in text_b

    # Consent rows are conversation-scoped and cannot authorize each other.
    consents = list(
        session.scalars(
            select(ConsentRecord)
            .where(
                ConsentRecord.conversation_id.in_(
                    [conversation_a, conversation_b]
                )
            )
            .order_by(ConsentRecord.id)
        ).all()
    )
    assert len(consents) == 2
    consent_a = next(
        row for row in consents if row.conversation_id == conversation_a
    )
    consent_b = next(
        row for row in consents if row.conversation_id == conversation_b
    )
    assert consent_a.id != consent_b.id
    assert consent_a.granted is True
    assert consent_b.granted is True
    assert consent_a.wording_shown == LEAD_CONSENT_REQUEST_WORDING
    assert consent_b.wording_shown == LEAD_CONSENT_REQUEST_WORDING
    assert (
        is_valid_lead_capture_consent(
            session,
            consent_id=consent_a.id,
            conversation_id=conversation_b,
        )
        is False
    )
    assert (
        is_valid_contact_storage_consent(
            session,
            consent_id=consent_b.id,
            conversation_id=conversation_a,
        )
        is False
    )

    # Leads belong to their own conversation and cannot be retrieved elsewhere.
    lead_a = find_latest_lead_for_conversation(
        session, conversation_id=conversation_a
    )
    lead_b = find_latest_lead_for_conversation(
        session, conversation_id=conversation_b
    )
    assert lead_a is not None and lead_b is not None
    assert lead_a.id != lead_b.id
    assert lead_a.name == name_a
    assert lead_a.phone == phone_a
    assert lead_a.email == email_a
    assert lead_a.consent_id == consent_a.id
    assert lead_b.name == name_b
    assert lead_b.phone == phone_b
    assert lead_b.email == email_b
    assert lead_b.consent_id == consent_b.id
    assert (
        find_lead_for_contact_in_conversation(
            session,
            conversation_id=conversation_a,
            phone=phone_b,
            email=email_b,
        )
        is None
    )
    assert (
        find_lead_for_contact_in_conversation(
            session,
            conversation_id=conversation_b,
            phone=phone_a,
            email=email_a,
        )
        is None
    )
    assert (
        session.scalar(
            select(func.count())
            .select_from(Lead)
            .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
            .where(ConsentRecord.conversation_id == conversation_a)
        )
        == 1
    )
    assert (
        session.scalar(
            select(func.count())
            .select_from(Lead)
            .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
            .where(ConsentRecord.conversation_id == conversation_b)
        )
        == 1
    )

    # Viewing requests and handoffs keep their own links and summaries.
    viewing_a = session.scalar(
        select(ViewingRequest)
        .where(ViewingRequest.conversation_id == conversation_a)
        .order_by(ViewingRequest.id.desc())
        .limit(1)
    )
    viewing_b = session.scalar(
        select(ViewingRequest)
        .where(ViewingRequest.conversation_id == conversation_b)
        .order_by(ViewingRequest.id.desc())
        .limit(1)
    )
    assert viewing_a is not None and viewing_b is not None
    assert viewing_a.id != viewing_b.id
    assert viewing_a.status == "requested"
    assert viewing_b.status == "requested"
    assert viewing_a.property_id == prop_a
    assert viewing_b.property_id == prop_b
    assert viewing_a.lead_id == lead_a.id
    assert viewing_b.lead_id == lead_b.id
    assert viewing_a.consent_id == consent_a.id
    assert viewing_b.consent_id == consent_b.id
    assert viewing_a.preferred_time_text == "Saturday morning"
    assert viewing_b.preferred_time_text == "Sunday afternoon"
    assert viewing_a.phone == phone_a
    assert viewing_b.phone == phone_b

    handoff_a = session.scalar(
        select(Handoff)
        .where(Handoff.conversation_id == conversation_a)
        .order_by(Handoff.id.desc())
        .limit(1)
    )
    handoff_b = session.scalar(
        select(Handoff)
        .where(Handoff.conversation_id == conversation_b)
        .order_by(Handoff.id.desc())
        .limit(1)
    )
    assert handoff_a is not None and handoff_b is not None
    assert handoff_a.id != handoff_b.id
    assert handoff_a.status == "open"
    assert handoff_b.status == "open"
    assert handoff_a.reason == "explicit_human_request"
    assert handoff_b.reason == "explicit_human_request"
    assert handoff_a.lead_id == lead_a.id
    assert handoff_b.lead_id == lead_b.id
    assert handoff_a.consent_id == consent_a.id
    assert handoff_b.consent_id == consent_b.id
    assert handoff_a.customer_name == name_a
    assert handoff_a.phone == phone_a
    assert handoff_a.email == email_a
    assert handoff_b.customer_name == name_b
    assert handoff_b.phone == phone_b
    assert handoff_b.email == email_b
    assert handoff_a.summary["saved_preferences"]["area"] == "Bole"
    assert handoff_a.summary["contact_details"]["phone"] == phone_a
    assert {
        item["id"] for item in handoff_a.summary["properties_discussed"]
    } == {prop_a}
    assert handoff_b.summary["saved_preferences"]["area"] == "Yeka"
    assert handoff_b.summary["contact_details"]["phone"] == phone_b
    assert {
        item["id"] for item in handoff_b.summary["properties_discussed"]
    } == {prop_b}

    # Handoff summaries and contacts never cross.
    summary_a_text = json.dumps(handoff_a.summary, sort_keys=True)
    summary_b_text = json.dumps(handoff_b.summary, sort_keys=True)
    for forbidden in (name_b, phone_b, email_b, "Hanna", "Yeka"):
        assert forbidden not in summary_a_text
    for forbidden in (name_a, phone_a, email_a, "Abebe", "Bole"):
        assert forbidden not in summary_b_text
    assert f'"id": {prop_b}' not in summary_a_text
    assert f'"id": {prop_a}' not in summary_b_text

    # Audit view is per conversation, counts match, and contact details are
    # masked regardless of the underlying cross-conversation history.
    audit_a = build_conversation_audit(session, conversation_a)
    audit_b = build_conversation_audit(session, conversation_b)
    assert [row["id"] for row in audit_a["consents"]] == [consent_a.id]
    assert [row["id"] for row in audit_b["consents"]] == [consent_b.id]
    assert [row["id"] for row in audit_a["leads"]] == [lead_a.id]
    assert [row["id"] for row in audit_b["leads"]] == [lead_b.id]
    assert [row["id"] for row in audit_a["viewing_requests"]] == [
        viewing_a.id
    ]
    assert [row["id"] for row in audit_b["viewing_requests"]] == [
        viewing_b.id
    ]
    assert [row["id"] for row in audit_a["handoffs"]] == [handoff_a.id]
    assert [row["id"] for row in audit_b["handoffs"]] == [handoff_b.id]
    audit_a_text = json.dumps(audit_a, sort_keys=True, default=str)
    audit_b_text = json.dumps(audit_b, sort_keys=True, default=str)
    for forbidden in (name_b, phone_b, email_b, "Yeka"):
        assert forbidden not in audit_a_text
    for forbidden in (name_a, phone_a, email_a, "Bole"):
        assert forbidden not in audit_b_text
    for forbidden in (name_a, phone_a, email_a):
        assert forbidden not in audit_a_text
    for forbidden in (name_b, phone_b, email_b):
        assert forbidden not in audit_b_text

    summaries = {
        row["id"]: row
        for row in list_conversation_summaries(session, limit=200)
    }
    assert summaries[conversation_a]["lead_count"] == 1
    assert summaries[conversation_a]["viewing_request_count"] == 1
    assert summaries[conversation_a]["handoff_count"] == 1
    assert summaries[conversation_b]["lead_count"] == 1
    assert summaries[conversation_b]["viewing_request_count"] == 1
    assert summaries[conversation_b]["handoff_count"] == 1
