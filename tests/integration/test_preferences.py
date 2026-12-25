"""Non-destructive PostgreSQL tests for conversation preferences."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.agent.runtime import run_agent
from app.db.conversations import append_message, ensure_conversation, load_messages
from app.db.engine import engine
from app.db.models import Conversation, CustomerPreference, TurnTrace
from app.db.preferences import load_preferences, save_preferences
from app.llm.client import LLMMessage, LLMProviderError, LLMResponse
from app.llm.fake import FakeLLMClient
from app.preferences import PreferenceValues


@pytest.fixture()
def conversation_ids():
    ids: list[str] = []
    yield ids
    if not ids:
        return
    with Session(engine) as session:
        session.execute(
            delete(Conversation).where(Conversation.id.in_(ids))
        )
        session.commit()


def _new_id(prefix: str, conversation_ids: list[str]) -> str:
    conversation_id = f"{prefix}-{uuid4().hex}"
    conversation_ids.append(conversation_id)
    return conversation_id


def session_factory():
    return Session(engine)


def test_save_load_update_and_clear_preferences_round_trip(conversation_ids):
    conversation_id = _new_id("pref-roundtrip", conversation_ids)

    with Session(engine) as session:
        with session.begin():
            saved = save_preferences(
                session,
                conversation_id,
                {
                    "area": "Bole",
                    "listing_type": "rent",
                    "property_type": "apartment",
                    "bedrooms": 2,
                    "min_budget_etb": 20_000,
                    "max_budget_etb": 50_000,
                    "furnished": True,
                },
            )
        assert saved == PreferenceValues(
            area="Bole",
            listing_type="rent",
            property_type="apartment",
            bedrooms=2,
            min_budget_etb=20_000,
            max_budget_etb=50_000,
            furnished=True,
        )

    with Session(engine) as session:
        assert load_preferences(session, conversation_id) == saved

    with Session(engine) as session:
        with session.begin():
            updated = save_preferences(
                session,
                conversation_id,
                {"area": "Yeka"},
            )
        assert updated.area == "Yeka"
        assert updated.listing_type == "rent"
        assert updated.property_type == "apartment"
        assert updated.bedrooms == 2
        assert updated.min_budget_etb == 20_000
        assert updated.max_budget_etb == 50_000
        assert updated.furnished is True

    with Session(engine) as session:
        with session.begin():
            cleared = save_preferences(
                session,
                conversation_id,
                {"area": None, "max_budget_etb": None},
            )
        assert cleared.area is None
        assert cleared.max_budget_etb is None
        assert cleared.min_budget_etb == 20_000
        assert cleared.listing_type == "rent"


def test_preferences_are_isolated_between_conversations(conversation_ids):
    conversation_a = _new_id("pref-iso-a", conversation_ids)
    conversation_b = _new_id("pref-iso-b", conversation_ids)

    with Session(engine) as session:
        with session.begin():
            save_preferences(
                session,
                conversation_a,
                {"area": "Bole", "listing_type": "rent"},
            )
            save_preferences(
                session,
                conversation_b,
                {"area": "Yeka", "listing_type": "sale"},
            )

    with Session(engine) as session:
        assert load_preferences(session, conversation_a) == PreferenceValues(
            area="Bole",
            listing_type="rent",
        )
        assert load_preferences(session, conversation_b) == PreferenceValues(
            area="Yeka",
            listing_type="sale",
        )


def test_append_message_updates_conversation_timestamp(conversation_ids):
    conversation_id = _new_id("pref-timestamp", conversation_ids)
    old_timestamp = datetime(2000, 1, 1, tzinfo=timezone.utc)

    with Session(engine) as session:
        with session.begin():
            conversation = ensure_conversation(session, conversation_id)
            conversation.updated_at = old_timestamp

    with Session(engine) as session:
        with session.begin():
            append_message(
                session,
                conversation_id,
                LLMMessage(role="user", content="Hello"),
            )

    with Session(engine) as session:
        conversation = session.get(Conversation, conversation_id)
        assert conversation is not None
        assert conversation.updated_at > old_timestamp


def test_runtime_persists_preferences_across_turns_and_failed_turns(
    conversation_ids,
):
    conversation_id = _new_id("pref-runtime", conversation_ids)

    first = FakeLLMClient([LLMResponse(content="Search noted.", model="fake")])
    first_result = run_agent(
        conversation_id,
        "Find a rental apartment in Bole under 50,000 ETB.",
        client=first,
        session_factory=session_factory,
    )
    assert first_result.outcome == "completed"

    second = FakeLLMClient([LLMResponse(content="Updated.", model="fake")])
    second_result = run_agent(
        conversation_id,
        "Change area to Yeka.",
        client=second,
        session_factory=session_factory,
    )
    assert second_result.outcome == "completed"

    with Session(engine) as session:
        assert load_preferences(session, conversation_id) == PreferenceValues(
            area="Yeka",
            listing_type="rent",
            property_type="apartment",
            max_budget_etb=50_000,
        )

    failed = FakeLLMClient([LLMProviderError("secret provider detail")])
    failed_result = run_agent(
        conversation_id,
        "Hello again",
        client=failed,
        session_factory=session_factory,
    )
    assert failed_result.outcome == "provider_error"
    assert "secret provider detail" not in failed_result.reply

    with Session(engine) as session:
        messages = load_messages(session, conversation_id)
        assert messages[-1] == LLMMessage(
            role="assistant",
            content=failed_result.reply,
        )
        trace = session.scalar(
            select(TurnTrace).where(
                TurnTrace.trace_id == failed_result.trace_id
            )
        )
        assert trace is not None
        assert trace.outcome == "provider_error"
        assert trace.assistant_response == failed_result.reply

        preference_row = session.get(CustomerPreference, conversation_id)
        assert preference_row is not None
        assert preference_row.area == "Yeka"
