"""Non-destructive Week 5 raw-message privacy and retention verification."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.agent.runtime import run_agent
from app.audit import build_conversation_audit, render_conversation_audit
from app.consent import LEAD_CONSENT_REQUEST_WORDING
from app.db.engine import engine
from app.db.models import (
    ConsentRecord,
    ConversationMessage,
    Handoff,
    Lead,
    ViewingRequest,
)
from app.llm.client import LLMResponse, ToolCall
from app.llm.fake import FakeLLMClient
from app.privacy import RAW_MESSAGE_RETENTION_POLICY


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
    return f"conv-week5-privacy-{uuid4().hex}"


def unique_phone() -> str:
    digits = f"9{uuid4().int % 100_000_000:08d}"
    return f"+251{digits}"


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


def run_turn(session_factory, conversation: str, message: str, outcomes):
    fake = FakeLLMClient(outcomes)
    result = run_agent(
        conversation,
        message,
        client=fake,
        session_factory=session_factory,
    )
    return result, len(fake.requests)


def test_refusal_retains_raw_history_masks_audit_and_stores_no_structured_contact(
    session_factory,
    session,
):
    conversation = conversation_id()
    phone = unique_phone()
    name = "Hanna Bekele"
    raw_volunteered_message = (
        f"My name is {name} and my phone is {phone}. "
        "Please save my details."
    )

    # 1. Customer volunteers contact details and asks to save a lead: blocked
    # until consent, which asks the canonical question.
    result, _ = run_turn(
        session_factory,
        conversation,
        raw_volunteered_message,
        [
            tool_response(
                (
                    "save_customer_lead",
                    {"name": name, "phone": phone},
                )
            ),
            text_response("I need permission first."),
        ],
    )
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING

    # 2. Explicit refusal is recorded, without creating structured contact.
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

    # 3. A later escalation still works, but contact remains absent from the
    # handoff row and structured summary.
    result, calls = run_turn(
        session_factory,
        conversation,
        "I need a human.",
        [],
    )
    assert result.outcome == "completed"
    assert calls == 0
    session.expire_all()

    # Operational history is retained verbatim; the policy does not silently
    # delete or rewrite persisted messages.
    raw_rows = list(
        session.scalars(
            select(ConversationMessage)
            .where(ConversationMessage.conversation_id == conversation)
            .order_by(ConversationMessage.id)
        ).all()
    )
    raw_text = json.dumps(
        [row.payload for row in raw_rows],
        ensure_ascii=False,
        sort_keys=True,
    )
    assert raw_volunteered_message in raw_text
    assert phone in raw_text

    # No structured lead, viewing request, or consented contact exists.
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
            .select_from(ViewingRequest)
            .where(ViewingRequest.conversation_id == conversation)
        )
        == 0
    )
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
    assert consents[0].created_at is not None

    handoff = session.scalar(
        select(Handoff)
        .where(Handoff.conversation_id == conversation)
        .order_by(Handoff.id.desc())
        .limit(1)
    )
    assert handoff is not None
    assert handoff.status == "open"
    assert handoff.customer_name is None
    assert handoff.phone is None
    assert handoff.email is None
    assert handoff.consent_id is None
    assert handoff.lead_id is None
    summary_text = json.dumps(handoff.summary, ensure_ascii=False, sort_keys=True)
    assert name not in summary_text
    assert phone not in summary_text
    assert handoff.summary["contact_details"] is None

    # Audit output masks raw volunteered contact details while preserving the
    # refusal consent audit record and retention-policy statement.
    audit = build_conversation_audit(session, conversation)
    assert audit["retention_policy"]["raw_message_retention"] == (
        RAW_MESSAGE_RETENTION_POLICY
    )
    assert len(audit["consents"]) == 1
    assert audit["consents"][0]["granted"] is False
    assert audit["leads"] == []
    assert len(audit["handoffs"]) == 1
    serialized_audit = json.dumps(
        audit,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    rendered_audit = render_conversation_audit(audit)
    for sensitive in (name, phone):
        assert sensitive not in serialized_audit
        assert sensitive not in rendered_audit
