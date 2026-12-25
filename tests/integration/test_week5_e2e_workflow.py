"""Non-destructive end-to-end Week 5 workflow and audit trail test.

The full customer journey runs through the real runtime, tools, and PostgreSQL
helpers inside a transaction that is rolled back at teardown.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.agent.runtime import run_agent
from app.audit import (
    build_conversation_audit,
    render_conversation_audit,
)
from app.consent import LEAD_CONSENT_REQUEST_WORDING
from app.db.actions import (
    find_lead_for_contact_in_conversation,
    find_latest_lead_for_conversation,
)
from app.db.engine import engine
from app.db.models import (
    ConsentRecord,
    Conversation,
    ConversationMessage,
    CustomerPreference,
    Handoff,
    Lead,
    Property,
    TurnTrace,
    ViewingRequest,
)
from app.db.preferences import load_preferences
from app.handoff import (
    REQUIRED_HANDOFF_SUMMARY_KEYS,
    validate_handoff_summary,
)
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


def conversation_id() -> str:
    return f"conv-week5-e2e-{uuid4().hex}"


def unique_phone() -> str:
    digits = f"9{uuid4().int % 100_000_000:08d}"
    return f"+251{digits}"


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


def run_turn(
    session_factory,
    conversation: str,
    message: str,
    outcomes: list[LLMResponse],
):
    fake = FakeLLMClient(outcomes)
    result = run_agent(
        conversation,
        message,
        client=fake,
        session_factory=session_factory,
    )
    return result, len(fake.requests)


def test_full_customer_workflow_from_preferences_to_audited_handoff(
    session_factory,
    session,
):
    conversation = conversation_id()
    phone = unique_phone()
    email = unique_email()
    name = "Abebe Tesfaye"
    prop_id = session.scalar(select(func.min(Property.id)))
    assert prop_id is not None

    # 1. Conversation start and initial requirements/preferences.
    result, calls = run_turn(
        session_factory,
        conversation,
        "Find a rental apartment in Bole under 50,000 ETB with 2 bedrooms.",
        [text_response("I noted your search preferences.")],
    )
    assert result.outcome == "completed"
    assert calls == 1
    assert result.reply == "I noted your search preferences."
    assert session.get(Conversation, conversation) is not None
    initial = load_preferences(session, conversation)
    assert initial.area == "Bole"
    assert initial.listing_type == "rent"
    assert initial.property_type == "apartment"
    assert initial.bedrooms == 2
    assert initial.max_budget_etb == 50_000
    assert initial.min_budget_etb is None
    preference_row = session.get(CustomerPreference, conversation)
    assert preference_row is not None
    assert preference_row.updated_at is not None
    message_count = session.scalar(
        select(func.count())
        .select_from(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation)
    )
    assert message_count == 2

    # 2. Later preference update preserves omitted fields.
    result, calls = run_turn(
        session_factory,
        conversation,
        "Change area to Yeka.",
        [text_response("Updated the area to Yeka.")],
    )
    assert result.outcome == "completed"
    assert calls == 1
    session.expire_all()
    updated = load_preferences(session, conversation)
    assert updated.area == "Yeka"
    assert updated.listing_type == "rent"
    assert updated.property_type == "apartment"
    assert updated.bedrooms == 2
    assert updated.max_budget_etb == 50_000
    message_count = session.scalar(
        select(func.count())
        .select_from(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation)
    )
    assert message_count == 4

    # 3. Lead attempt before consent is blocked and asks canonical consent.
    result, calls = run_turn(
        session_factory,
        conversation,
        (
            f"My name is {name} and my phone is {phone}. "
            "Please save my details."
        ),
        [
            tool_response(
                (
                    "save_customer_lead",
                    {"name": name, "phone": phone},
                )
            ),
            text_response("Your details were saved."),
        ],
    )
    assert result.outcome == "completed"
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    assert calls == 2
    session.expire_all()
    assert (
        session.scalar(
            select(func.count())
            .select_from(Lead)
            .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
            .where(ConsentRecord.conversation_id == conversation)
        )
        == 0
    )
    assert (
        session.scalar(
            select(func.count())
            .select_from(ConsentRecord)
            .where(ConsentRecord.conversation_id == conversation)
        )
        == 0
    )
    blocked_trace = session.scalar(
        select(TurnTrace).where(TurnTrace.trace_id == result.trace_id)
    )
    assert blocked_trace is not None
    assert any(
        error.get("code") == "consent_required"
        for error in (blocked_trace.errors or [])
    )

    # 4. Explicit consent authorizes lead creation on the next turn; the
    # property detail result becomes evidence for the later handoff summary.
    result, calls = run_turn(
        session_factory,
        conversation,
        "Yes, I agree.",
        [
            tool_response(
                (
                    "save_customer_lead",
                    {
                        "name": name,
                        "phone": phone,
                        "email": email,
                    },
                ),
                (
                    "get_property_details",
                    {"property_id": prop_id},
                ),
            ),
            text_response("Your contact details were saved."),
        ],
    )
    assert result.outcome == "completed"
    assert result.reply == "Your contact details were saved."
    assert calls == 2
    session.expire_all()
    consents = list(
        session.scalars(
            select(ConsentRecord)
            .where(ConsentRecord.conversation_id == conversation)
            .order_by(ConsentRecord.id)
        ).all()
    )
    assert len(consents) == 1
    consent = consents[0]
    assert consent.purpose == "lead_capture"
    assert consent.granted is True
    assert consent.wording_shown == LEAD_CONSENT_REQUEST_WORDING
    assert consent.created_at is not None

    lead = find_latest_lead_for_conversation(
        session,
        conversation_id=conversation,
    )
    assert lead is not None
    assert lead.name == name
    assert lead.phone == phone
    assert lead.email == email
    assert lead.status == "new"
    assert lead.consent_id == consent.id

    # 5. Viewing request is stored as requested and linked to conversation,
    # consent, and same-conversation lead.
    result, calls = run_turn(
        session_factory,
        conversation,
        (
            f"I would like to view property {prop_id} on Saturday morning. "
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
                        "preferred_time_text": "Saturday morning",
                    },
                )
            ),
            text_response(
                "Your viewing request has been submitted. The agency will "
                "contact you to confirm."
            ),
        ],
    )
    assert result.outcome == "completed"
    assert calls == 2
    assert "confirmed" not in result.reply.lower()
    session.expire_all()
    viewing = session.scalar(
        select(ViewingRequest)
        .where(ViewingRequest.conversation_id == conversation)
        .order_by(ViewingRequest.id.desc())
        .limit(1)
    )
    assert viewing is not None
    assert viewing.status == "requested"
    assert viewing.conversation_id == conversation
    assert viewing.property_id == prop_id
    assert viewing.lead_id == lead.id
    assert viewing.consent_id == consent.id
    assert viewing.preferred_time_text == "Saturday morning"
    assert viewing.name == name
    assert viewing.phone == phone

    # 6. Deterministic escalation creates an open handoff with a complete
    # actionable summary and no model call.
    result, calls = run_turn(
        session_factory,
        conversation,
        "I need a human.",
        [],
    )
    assert result.outcome == "completed"
    assert calls == 0
    assert "not responded yet" in result.reply
    session.expire_all()
    handoff = session.scalar(
        select(Handoff)
        .where(Handoff.conversation_id == conversation)
        .order_by(Handoff.id.desc())
        .limit(1)
    )
    assert handoff is not None
    assert handoff.status == "open"
    assert handoff.reason == "explicit_human_request"
    assert handoff.conversation_id == conversation
    assert handoff.lead_id == lead.id
    assert handoff.consent_id == consent.id
    assert handoff.customer_name == name
    assert handoff.phone == phone
    assert handoff.email == email
    summary = handoff.summary
    assert isinstance(summary, dict)
    assert REQUIRED_HANDOFF_SUMMARY_KEYS <= set(summary)
    validate_handoff_summary(summary)
    assert summary["saved_preferences"]["area"] == "Yeka"
    assert summary["saved_preferences"]["listing_type"] == "rent"
    assert summary["saved_preferences"]["property_type"] == "apartment"
    assert summary["saved_preferences"]["bedrooms"] == 2
    assert summary["saved_preferences"]["max_budget_etb"] == 50_000
    assert summary["customer_requirements"] == summary["saved_preferences"]
    assert summary["reason"] == "explicit_human_request"
    assert summary["reason_for_escalation"]
    assert summary["suggested_next_action"]
    assert summary["contact_details"] == {
        "name": name,
        "phone": phone,
        "email": email,
    }
    assert any(
        item.get("id") == prop_id
        for item in summary["properties_discussed"]
    )

    # 7. Audit trail is derived only from existing records, includes the full
    # workflow timeline, and masks customer contact details.
    audit = build_conversation_audit(session, conversation)
    assert audit["conversation_found"] is True
    assert audit["conversation"]["id"] == conversation
    assert len(audit["messages"]) >= 8
    assert any(
        message["message_type"] == "user" for message in audit["messages"]
    )
    assert any(
        message["message_type"] == "assistant" for message in audit["messages"]
    )
    assert any(
        message["message_type"] == "tool_call" for message in audit["messages"]
    )
    assert audit["preferences"]["values"]["area"] == "Yeka"
    preference_messages = [
        update["message_id"] for update in audit["preference_updates"]
    ]
    assert len(set(preference_messages)) >= 2
    assert len(audit["consents"]) == 1
    assert audit["consents"][0]["granted"] is True
    assert audit["consents"][0]["wording_shown"] == (
        LEAD_CONSENT_REQUEST_WORDING
    )
    assert audit["consents"][0]["created_at"] is not None
    assert len(audit["leads"]) == 1
    assert audit["leads"][0]["status"] == "new"
    assert audit["leads"][0]["consent_id"] == consent.id
    assert len(audit["viewing_requests"]) == 1
    assert audit["viewing_requests"][0]["status"] == "requested"
    assert audit["viewing_requests"][0]["property_id"] == prop_id
    assert len(audit["handoffs"]) == 1
    assert audit["handoffs"][0]["status"] == "open"
    assert audit["handoffs"][0]["reason"] == "explicit_human_request"
    assert audit["handoffs"][0]["summary"]["saved_preferences"]["area"] == (
        "Yeka"
    )

    rendered = render_conversation_audit(audit)
    serialized = json.dumps(audit, sort_keys=True, default=str)
    for sensitive in (name, phone, email, "Abebe", "Tesfaye"):
        assert sensitive not in serialized
        assert sensitive not in rendered
    assert "***" in rendered
    assert "conversation audit" in rendered.lower()

    # Same-conversation retrieval still works and cross-conversation lookup
    # does not leak this lead.
    assert (
        find_lead_for_contact_in_conversation(
            session,
            conversation_id=conversation,
            phone=phone,
            email=None,
        )
        is not None
    )
    assert (
        find_lead_for_contact_in_conversation(
            session,
            conversation_id=conversation_id(),
            phone=phone,
            email=None,
        )
        is None
    )


def test_refused_consent_stops_lead_and_records_append_only_audit(
    session_factory,
    session,
):
    conversation = conversation_id()
    phone = unique_phone()
    name = "Hanna Bekele"

    # First turn blocks the lead attempt and asks canonical consent.
    result, _ = run_turn(
        session_factory,
        conversation,
        (
            f"My name is {name} and my phone is {phone}. "
            "Please save my details."
        ),
        [
            tool_response(
                (
                    "save_customer_lead",
                    {"name": name, "phone": phone},
                )
            ),
            text_response("Your details were saved."),
        ],
    )
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING

    # Explicit refusal is recorded, short-circuits the model, and stores no
    # lead or contact record.
    result, calls = run_turn(
        session_factory,
        conversation,
        "No, do not share my details.",
        [],
    )
    assert result.outcome == "completed"
    assert calls == 0
    assert result.reply == (
        "Understood. I won't share or save your contact details."
    )
    result, calls = run_turn(
        session_factory,
        conversation,
        "Please save my details anyway.",
        [
            tool_response(
                (
                    "save_customer_lead",
                    {"name": name, "phone": phone},
                )
            ),
            text_response("Saved."),
        ],
    )
    assert calls == 2
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    session.expire_all()

    consents = list(
        session.scalars(
            select(ConsentRecord)
            .where(ConsentRecord.conversation_id == conversation)
            .order_by(ConsentRecord.id)
        ).all()
    )
    assert len(consents) == 1
    assert consents[0].granted is False
    assert consents[0].wording_shown == LEAD_CONSENT_REQUEST_WORDING
    assert (
        session.scalar(
            select(func.count())
            .select_from(Lead)
            .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
            .where(ConsentRecord.conversation_id == conversation)
        )
        == 0
    )

    audit = build_conversation_audit(session, conversation)
    assert audit["leads"] == []
    assert len(audit["consents"]) == 1
    assert audit["consents"][0]["granted"] is False
    assert audit["consents"][0]["created_at"] is not None
    serialized = json.dumps(audit, sort_keys=True, default=str)
    assert phone not in serialized
    assert name not in serialized
