"""Non-destructive Week 5 end-to-end do-not-contact runtime coverage."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.agent.runtime import run_agent
from app.db.actions import (
    LEAD_CAPTURE_PURPOSE,
    create_lead,
    find_latest_lead_for_conversation,
    record_consent,
    update_lead_status,
)
from app.db.engine import engine
from app.db.models import Handoff, Lead, Property, TurnTrace, ViewingRequest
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
    return f"conv-week5-dnc-{prefix}-{uuid4().hex}"


def unique_phone() -> str:
    return f"+2519{uuid4().int % 100_000_000:08d}"


def unique_email() -> str:
    return f"{uuid4().hex}@example.com"


def text_response(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="fake-model")


def tool_response(*calls: tuple[str, dict]) -> LLMResponse:
    return LLMResponse(
        content="",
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


def grant_consent(session_factory, conversation: str) -> int:
    with session_factory() as session:
        with session.begin():
            consent = record_consent(
                session,
                conversation_id=conversation,
                purpose=LEAD_CAPTURE_PURPOSE,
                wording_shown="I agree to be contacted about my inquiry.",
                granted=True,
            )
            return consent.id


def create_dnc_lead(
    session_factory,
    *,
    conversation: str,
    name: str,
    phone: str,
    email: str | None,
    property_id: int | None = None,
) -> int:
    with session_factory() as session:
        with session.begin():
            consent = record_consent(
                session,
                conversation_id=conversation,
                purpose=LEAD_CAPTURE_PURPOSE,
                wording_shown="I agree to be contacted about my inquiry.",
                granted=True,
            )
            lead = create_lead(
                session,
                consent_id=consent.id,
                conversation_id=conversation,
                name=name,
                phone=phone,
                email=email,
                property_id=property_id,
            )
            update_lead_status(
                session,
                lead_id=lead.id,
                status="do_not_contact",
            )
            return lead.id


def test_dnc_blocks_model_generated_lead_creation_end_to_end(
    session_factory,
    session,
):
    original_conversation = conversation_id("lead-original")
    target_conversation = conversation_id("lead-target")
    phone = unique_phone()
    email = unique_email()
    original_lead_id = create_dnc_lead(
        session_factory,
        conversation=original_conversation,
        name="Blocked Customer",
        phone=phone,
        email=email,
    )
    grant_consent(session_factory, target_conversation)

    fake = FakeLLMClient(
        [
            tool_response(
                (
                    "save_customer_lead",
                    {
                        "name": "Blocked Customer",
                        "phone": phone,
                        "email": email,
                    },
                )
            ),
            text_response("I can't save this contact."),
        ]
    )
    result = run_agent(
        target_conversation,
        "Please save my details.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert result.reply == "I can't save this contact."
    session.expire_all()
    assert (
        session.scalar(
            select(func.count()).select_from(Lead).where(Lead.phone == phone)
        )
        == 1
    )
    assert (
        find_latest_lead_for_conversation(
            session,
            conversation_id=target_conversation,
        )
        is None
    )
    original = session.get(Lead, original_lead_id)
    assert original is not None
    assert original.status == "do_not_contact"
    # Verify the blocked tool result from the persisted trace.
    trace = session.scalar(
        select(TurnTrace).where(TurnTrace.trace_id == result.trace_id)
    )
    assert trace is not None
    assert any(
        item.get("code") == "do_not_contact"
        for item in (trace.errors or [])
    )
    assert trace.tool_results[0]["result"]["error"]["code"] == "do_not_contact"


def test_dnc_blocks_model_generated_viewing_request_end_to_end(
    session_factory,
    session,
):
    original_conversation = conversation_id("viewing-original")
    target_conversation = conversation_id("viewing-target")
    phone = unique_phone()
    email = unique_email()
    property_id = session.scalar(select(func.min(Property.id)))
    assert property_id is not None
    create_dnc_lead(
        session_factory,
        conversation=original_conversation,
        name="Blocked Customer",
        phone=phone,
        email=email,
        property_id=property_id,
    )
    grant_consent(session_factory, target_conversation)

    fake = FakeLLMClient(
        [
            tool_response(
                (
                    "create_viewing_request",
                    {
                        "property_id": property_id,
                        "name": "Blocked Customer",
                        "phone": phone,
                        "email": email,
                        "preferred_time_text": "Saturday morning",
                    },
                )
            ),
            text_response("I can't create a viewing request for this contact."),
        ]
    )
    result = run_agent(
        target_conversation,
        "I would like to view this property.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    session.expire_all()
    assert (
        session.scalar(
            select(func.count())
            .select_from(ViewingRequest)
            .where(ViewingRequest.conversation_id == target_conversation)
        )
        == 0
    )
    trace = session.scalar(
        select(TurnTrace).where(TurnTrace.trace_id == result.trace_id)
    )
    assert trace is not None
    assert any(
        item.get("code") == "do_not_contact"
        for item in (trace.errors or [])
    )
    assert trace.tool_results[0]["result"]["error"]["code"] == "do_not_contact"


def test_dnc_runtime_escalation_omits_prohibited_contact_from_handoff(
    session_factory,
    session,
):
    conversation = conversation_id("handoff")
    phone = unique_phone()
    email = unique_email()
    name = "Blocked Customer"
    lead_id = create_dnc_lead(
        session_factory,
        conversation=conversation,
        name=name,
        phone=phone,
        email=email,
    )

    fake = FakeLLMClient([])
    result = run_agent(
        conversation,
        "I need a human.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert fake.requests == []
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
    assert handoff.customer_name is None
    assert handoff.phone is None
    assert handoff.email is None
    assert handoff.consent_id is None
    assert handoff.lead_id is None
    summary_text = json.dumps(
        handoff.summary,
        ensure_ascii=False,
        sort_keys=True,
    )
    assert name not in summary_text
    assert phone not in summary_text
    assert email not in summary_text
    assert handoff.summary["contact_details"] is None
    original = session.get(Lead, lead_id)
    assert original is not None
    assert original.status == "do_not_contact"


def test_model_supplied_trusted_fields_cannot_bypass_dnc_or_consent(
    session_factory,
    session,
):
    original_conversation = conversation_id("bypass-original")
    target_conversation = conversation_id("bypass-target")
    phone = unique_phone()
    email = unique_email()
    create_dnc_lead(
        session_factory,
        conversation=original_conversation,
        name="Blocked Customer",
        phone=phone,
        email=email,
    )
    consent_id = grant_consent(session_factory, target_conversation)

    fake = FakeLLMClient(
        [
            tool_response(
                (
                    "save_customer_lead",
                    {
                        "name": "Blocked Customer",
                        "phone": phone,
                        "email": email,
                        "status": "new",
                        "consent_id": consent_id,
                        "consent_confirmed": True,
                        "do_not_contact": False,
                    },
                )
            ),
            text_response("I can't accept those arguments."),
        ]
    )
    result = run_agent(
        target_conversation,
        "Please save my details.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    session.expire_all()
    assert (
        session.scalar(
            select(func.count()).select_from(Lead).where(Lead.phone == phone)
        )
        == 1
    )
    trace = session.scalar(
        select(TurnTrace).where(TurnTrace.trace_id == result.trace_id)
    )
    assert trace is not None
    assert any(
        item.get("code") == "invalid_arguments"
        for item in (trace.errors or [])
    )
