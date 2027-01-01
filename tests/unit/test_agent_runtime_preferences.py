"""Unit tests for runtime preference persistence and isolation."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict

from app.agent import real_estate_tools, runtime
from app.agent.real_estate_tools import build_property_tool_registry
from app.agent.runtime import _SAFE_REPLIES, run_agent
from app.agent.tools import RegisteredTool, ToolContext, ToolRegistry
from app.context import ConversationContextLimits
from app.db.search import PropertySearchResult
from app.llm.client import (
    LLMMessage,
    LLMProviderError,
    LLMResponse,
    ToolCall,
)
from app.llm.fake import FakeLLMClient
from app.preferences import (
    BUDGET_CONFLICT_CLARIFICATION,
    RELATIVE_BUDGET_CLARIFICATION,
    PreferenceValues,
)


class _FakeTransaction:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class _FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def begin(self):
        return _FakeTransaction()


class _FakeTrace:
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id


class _PreferenceStore:
    def __init__(self) -> None:
        self.messages: dict[str, list] = {}
        self.preferences: dict[str, PreferenceValues] = {}
        self.traces: dict[str, dict] = {}
        self.conversation_updates: dict[str, int] = {}
        self._trace_counter = 0

    def load_messages(self, session, conversation_id):
        return list(self.messages.get(conversation_id, []))

    def append_message(self, session, conversation_id, message):
        self.messages.setdefault(conversation_id, []).append(message)
        self.conversation_updates[conversation_id] = (
            self.conversation_updates.get(conversation_id, 0) + 1
        )
        return message

    def create_turn_trace(self, session, *, conversation_id, user_message):
        self._trace_counter += 1
        trace_id = f"trace-{self._trace_counter}"
        self.traces[trace_id] = {
            "conversation_id": conversation_id,
            "user_message": user_message,
            "outcome": "running",
        }
        return _FakeTrace(trace_id)

    def finish_turn_trace(self, session, trace_id, **kwargs):
        self.traces[trace_id].update(kwargs)
        return None

    def load_preferences(self, session, conversation_id):
        return self.preferences.get(conversation_id, PreferenceValues())

    def save_preferences(self, session, conversation_id, changes):
        current = self.preferences.get(conversation_id, PreferenceValues())
        values = PreferenceValues(
            **{**current.as_dict(), **changes}
        )
        self.preferences[conversation_id] = values
        return values

    def get_latest_consent(self, session, *, conversation_id, purpose):
        return None


@pytest.fixture()
def preference_store(monkeypatch):
    store = _PreferenceStore()
    monkeypatch.setattr(runtime, "load_messages", store.load_messages)
    monkeypatch.setattr(runtime, "append_message", store.append_message)
    monkeypatch.setattr(runtime, "create_turn_trace", store.create_turn_trace)
    monkeypatch.setattr(runtime, "finish_turn_trace", store.finish_turn_trace)
    monkeypatch.setattr(runtime, "load_preferences", store.load_preferences)
    monkeypatch.setattr(runtime, "save_preferences", store.save_preferences)
    monkeypatch.setattr(runtime, "get_latest_consent", store.get_latest_consent)
    return store


def session_factory():
    return _FakeSession()


def text_response(content):
    return LLMResponse(content=content, model="fake-model")


def tool_response(*calls):
    return LLMResponse(
        content="",
        model="fake-model",
        tool_calls=list(calls),
    )


class _SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area: str | None = None
    limit: int = 20


def search_registry(captured_contexts=None):
    def handler(arguments, context):
        if captured_contexts is not None:
            captured_contexts.append(context)
        return {
            "match_status": "no_match",
            "no_match_reason": "strict_filters_no_match",
            "message": "No listings match all requested criteria.",
            "applied_filters": {},
            "count": 0,
            "limit": arguments.limit,
            "resolved_area": None,
            "properties": [],
            "alternatives": [],
        }

    registry = ToolRegistry(allowed_tools={"search_properties"})
    registry.register(
        RegisteredTool(
            name="search_properties",
            description="Search test properties.",
            arguments_model=_SearchArgs,
            handler=handler,
        )
    )
    return registry


def test_runtime_persists_preferences_and_includes_them_in_prompt(
    preference_store,
):
    captured_contexts = []
    fake = FakeLLMClient(
        [
            tool_response(
                ToolCall(
                    id="call-1",
                    name="search_properties",
                    arguments={"limit": 5},
                )
            ),
            text_response("Search completed."),
        ]
    )

    result = run_agent(
        "conv-pref",
        "Find a rental apartment in Bole under 50,000 ETB with 2 bedrooms "
        "and furnished.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(captured_contexts),
    )

    assert result.outcome == "completed"
    assert preference_store.preferences["conv-pref"] == PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        furnished=True,
        max_budget_etb=50_000,
    )
    prompt = fake.requests[0].system_prompt
    assert "- area: Bole" in prompt
    assert "- listing_type: rent" in prompt
    assert "- property_type: apartment" in prompt
    assert "- bedrooms: 2" in prompt
    assert "- furnished: True" in prompt
    assert "- max_budget_etb: 50000" in prompt
    assert captured_contexts[0].preferences == preference_store.preferences[
        "conv-pref"
    ]
    assert [
        type(message).__name__
        for message in preference_store.messages["conv-pref"]
    ] == [
        "LLMMessage",
        "LLMToolCallMessage",
        "LLMToolResultMessage",
        "LLMMessage",
    ]


def test_runtime_multi_turn_updates_and_preserves_preferences(preference_store):
    first = FakeLLMClient([text_response("Search completed.")])
    run_agent(
        "conv-multi",
        "Find a rental apartment in Bole under 50,000 ETB.",
        client=first,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    second = FakeLLMClient([text_response("Updated.")])
    run_agent(
        "conv-multi",
        "Change area to Yeka.",
        client=second,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert preference_store.preferences["conv-multi"] == PreferenceValues(
        area="Yeka",
        listing_type="rent",
        property_type="apartment",
        max_budget_etb=50_000,
    )
    assert "- area: Yeka" in second.requests[0].system_prompt
    assert "- listing_type: rent" in second.requests[0].system_prompt
    assert "- max_budget_etb: 50000" in second.requests[0].system_prompt

    third = FakeLLMClient([text_response("Cleared.")])
    run_agent(
        "conv-multi",
        "Clear max budget.",
        client=third,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert preference_store.preferences["conv-multi"] == PreferenceValues(
        area="Yeka",
        listing_type="rent",
        property_type="apartment",
    )
    assert "- max_budget_etb" not in third.requests[0].system_prompt
    assert len(preference_store.messages["conv-multi"]) == 6


def test_runtime_relative_budget_request_updates_persisted_budget(
    preference_store,
):
    first = FakeLLMClient([text_response("Search completed.")])
    run_agent(
        "conv-relative",
        "Find a rental apartment in Bole under 50,000 ETB.",
        client=first,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )
    before = preference_store.preferences["conv-relative"]

    fake = FakeLLMClient([text_response("Updated the budget.")])
    result = run_agent(
        "conv-relative",
        "What about something cheaper?",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert result.reply == "Updated the budget."
    assert len(fake.requests) == 1
    after = preference_store.preferences["conv-relative"]
    assert after.max_budget_etb == 45_000
    assert after.area == before.area == "Bole"
    assert after.listing_type == before.listing_type == "rent"
    assert after.property_type == before.property_type == "apartment"
    assert after.bedrooms == before.bedrooms is None
    assert "- max_budget_etb: 45000" in fake.requests[0].system_prompt
    assert preference_store.messages["conv-relative"][-1] == LLMMessage(
        role="assistant",
        content="Updated the budget.",
    )
    trace = preference_store.traces[result.trace_id]
    assert trace["outcome"] == "completed"
    assert not any(
        item.get("code") == "preference_clarification"
        for item in trace["errors"]
    )


def test_runtime_relative_budget_without_reference_asks_for_clarification(
    preference_store,
):
    fake = FakeLLMClient([])
    result = run_agent(
        "conv-relative-missing",
        "What about something cheaper?",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert result.reply == RELATIVE_BUDGET_CLARIFICATION
    assert fake.requests == []
    assert preference_store.preferences.get("conv-relative-missing") is None
    trace = preference_store.traces[result.trace_id]
    assert trace["errors"][0]["code"] == "preference_clarification"


def test_runtime_context_window_preserves_preferences_and_current_message(
    preference_store,
):
    preference_store.preferences["conv-context"] = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        max_budget_etb=50_000,
    )
    preference_store.messages["conv-context"] = [
        LLMMessage(role="user", content="Old question one."),
        LLMMessage(role="assistant", content="Old answer one."),
        LLMMessage(role="user", content="Recent question two."),
        LLMMessage(role="assistant", content="Recent answer two."),
    ]
    fake = FakeLLMClient([text_response("Done.")])

    result = run_agent(
        "conv-context",
        "Current question.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
        context_limits=ConversationContextLimits(
            max_history_messages=2,
            max_context_tokens=2000,
        ),
    )

    assert result.outcome == "completed"
    history = fake.requests[0].history
    assert [message.content for message in history] == [
        "Recent question two.",
        "Recent answer two.",
        "Current question.",
    ]
    assert "- area: Bole" in fake.requests[0].system_prompt
    assert "- listing_type: rent" in fake.requests[0].system_prompt
    assert "- max_budget_etb: 50000" in fake.requests[0].system_prompt
    # The persisted conversation history is never trimmed.
    assert len(preference_store.messages["conv-context"]) == 6


def test_runtime_context_budget_failure_returns_deterministic_safe_reply(
    preference_store,
):
    fake = FakeLLMClient([])

    result = run_agent(
        "conv-context-too-large",
        "x" * 5000,
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
        context_limits=ConversationContextLimits(
            max_history_messages=5,
            max_context_tokens=50,
        ),
    )

    assert result.outcome == "completed"
    assert result.reply == _SAFE_REPLIES["context_budget_exceeded"]
    assert fake.requests == []
    assert preference_store.messages["conv-context-too-large"][-1] == (
        LLMMessage(
            role="assistant",
            content=_SAFE_REPLIES["context_budget_exceeded"],
        )
    )
    trace = preference_store.traces[result.trace_id]
    assert any(
        item.get("code") == "context_budget_exceeded"
        for item in trace["errors"]
    )


def test_runtime_budget_conflict_clarifies_and_preserves_preferences(
    preference_store,
):
    first = FakeLLMClient([text_response("Search completed.")])
    run_agent(
        "conv-conflict",
        "Find a rental in Bole between 50k and 80k.",
        client=first,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )
    before = preference_store.preferences["conv-conflict"]

    fake = FakeLLMClient([])
    result = run_agent(
        "conv-conflict",
        "Actually my max budget is 40k.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert result.reply == BUDGET_CONFLICT_CLARIFICATION
    assert fake.requests == []
    assert preference_store.preferences["conv-conflict"] == before


def test_runtime_two_conversations_keep_preferences_and_messages_isolated(
    preference_store,
):
    client_a = FakeLLMClient([text_response("A done.")])
    run_agent(
        "conv-a",
        "Find a rental apartment in Bole under 50k.",
        client=client_a,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )
    client_b = FakeLLMClient([text_response("B done.")])
    run_agent(
        "conv-b",
        "I want to buy a house in Yeka.",
        client=client_b,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert preference_store.preferences["conv-a"] == PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        max_budget_etb=50_000,
    )
    assert preference_store.preferences["conv-b"] == PreferenceValues(
        area="Yeka",
        listing_type="sale",
        property_type="house",
    )
    prompt_b = client_b.requests[0].system_prompt
    assert "- area: Yeka" in prompt_b
    assert "- listing_type: sale" in prompt_b
    assert "Bole" not in prompt_b
    assert "rent" not in prompt_b
    assert [message.content for message in preference_store.messages["conv-a"]] == [
        "Find a rental apartment in Bole under 50k.",
        "A done.",
    ]
    assert [message.content for message in preference_store.messages["conv-b"]] == [
        "I want to buy a house in Yeka.",
        "B done.",
    ]

    client_a2 = FakeLLMClient([text_response("A updated.")])
    run_agent(
        "conv-a",
        "Change area to CMC.",
        client=client_a2,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )
    assert preference_store.preferences["conv-a"].area == "CMC"
    assert preference_store.preferences["conv-b"].area == "Yeka"


def test_runtime_explicit_area_clear_persists_none_and_preserves_other_fields(
    preference_store,
):
    first = FakeLLMClient([text_response("Search completed.")])
    run_agent(
        "conv-clear",
        "Find a rental apartment in Bole under 50k.",
        client=first,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    second = FakeLLMClient([text_response("Area cleared.")])
    run_agent(
        "conv-clear",
        "Any area is fine.",
        client=second,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert preference_store.preferences["conv-clear"] == PreferenceValues(
        listing_type="rent",
        property_type="apartment",
        max_budget_etb=50_000,
    )
    assert "- area:" not in second.requests[0].system_prompt
    assert "- listing_type: rent" in second.requests[0].system_prompt


@pytest.mark.parametrize(
    ("outcome", "expected_reply"),
    [
        ("provider_error", _SAFE_REPLIES["provider_error"]),
        ("invalid_response", _SAFE_REPLIES["invalid_response"]),
    ],
)
def test_runtime_failed_turn_persists_safe_fallback_reply(
    preference_store,
    outcome,
    expected_reply,
):
    if outcome == "provider_error":
        fake = FakeLLMClient([LLMProviderError("secret provider detail")])
    else:
        fake = FakeLLMClient([LLMResponse(content="", model="fake-model")])

    result = run_agent(
        "conv-failed",
        "Hello",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == outcome
    assert result.reply == expected_reply
    assert preference_store.messages["conv-failed"] == [
        LLMMessage(role="user", content="Hello"),
        LLMMessage(role="assistant", content=expected_reply),
    ]
    assert preference_store.conversation_updates["conv-failed"] == 2
    trace = preference_store.traces[result.trace_id]
    assert trace["outcome"] == outcome
    assert trace["assistant_response"] == expected_reply
    assert "secret provider detail" not in str(trace)


def test_runtime_max_iterations_persists_safe_fallback_reply(preference_store):
    class _NoopArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

    registry = ToolRegistry(allowed_tools={"noop"})
    registry.register(
        RegisteredTool(
            name="noop",
            description="No-op tool.",
            arguments_model=_NoopArgs,
            handler=lambda arguments, context: {"ok": True},
        )
    )
    fake = FakeLLMClient(
        [tool_response(ToolCall(id="call-1", name="noop", arguments={}))]
    )

    result = run_agent(
        "conv-max-pref",
        "Keep going.",
        client=fake,
        session_factory=session_factory,
        tool_registry=registry,
        max_iterations=1,
    )

    assert result.outcome == "max_iterations"
    assert result.reply == _SAFE_REPLIES["max_iterations"]
    assert preference_store.messages["conv-max-pref"][-1] == LLMMessage(
        role="assistant",
        content=_SAFE_REPLIES["max_iterations"],
    )


def test_search_tool_uses_persisted_preferences_over_model_arguments(
    monkeypatch,
):
    captured_filters = []

    def fake_search_properties(session, filters, **kwargs):
        captured_filters.append(filters)
        return PropertySearchResult(
            properties=(),
            resolved_area=None,
            match_status="no_match",
            no_match_reason="strict_filters_no_match",
            message="No listings match all requested criteria.",
            applied_filters=filters.applied_filters(),
        )

    monkeypatch.setattr(
        real_estate_tools,
        "search_properties",
        fake_search_properties,
    )
    registry = build_property_tool_registry(session_factory=session_factory)
    preferences = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        furnished=True,
        max_budget_etb=50_000,
    )

    result = registry.execute(
        ToolCall(
            id="call-1",
            name="search_properties",
            arguments={
                "area": "Yeka",
                "listing_type": "sale",
                "property_type": "house",
                "bedrooms": 5,
                "furnished": False,
                "max_budget_etb": 999_999,
                "limit": 7,
            },
        ),
        context=ToolContext(preferences=preferences),
    )

    assert result.result["status"] == "ok"
    filters = captured_filters[0]
    assert filters.area == "Bole"
    assert filters.listing_type == "rent"
    assert filters.property_type == "apartment"
    assert filters.bedrooms == 2
    assert filters.furnished is True
    assert filters.max_price == 50_000
    assert filters.limit == 7


def test_search_tool_uses_model_arguments_without_runtime_preferences(
    monkeypatch,
):
    captured_filters = []

    def fake_search_properties(session, filters, **kwargs):
        captured_filters.append(filters)
        return PropertySearchResult(
            properties=(),
            resolved_area=None,
            match_status="no_match",
            no_match_reason="strict_filters_no_match",
            message="No listings match all requested criteria.",
            applied_filters=filters.applied_filters(),
        )

    monkeypatch.setattr(
        real_estate_tools,
        "search_properties",
        fake_search_properties,
    )
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name="search_properties",
            arguments={
                "area": "Yeka",
                "listing_type": "sale",
                "furnished": False,
                "limit": 5,
            },
        )
    )

    assert result.result["status"] == "ok"
    filters = captured_filters[0]
    assert filters.area == "Yeka"
    assert filters.listing_type == "sale"
    assert filters.furnished is False
    assert filters.limit == 5


def test_runtime_acknowledges_emotion_and_redirects_to_property_need(
    preference_store,
):
    fake = FakeLLMClient(
        [text_response("Which area would you like to focus on?")]
    )

    result = run_agent(
        "conv-emotion",
        "I'm so frustrated with this search. I need a rental in Bole.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert result.reply == (
        "I understand this has been frustrating. "
        "Which area would you like to focus on?"
    )
    assert "Customer tone cue: frustration" in fake.requests[0].system_prompt


def test_runtime_compacts_old_history_into_summary_and_preserves_context(
    preference_store,
):
    preference_store.preferences["conv-compaction"] = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        max_budget_etb=50_000,
    )
    old_message = (
        "I need a rental apartment in Bole under 50,000 ETB with 2 "
        "bedrooms, 2 bathrooms, parking and a balcony. I prefer a quiet place."
    )
    preference_store.messages["conv-compaction"] = [
        LLMMessage(role="user", content=old_message),
        LLMMessage(
            role="assistant",
            content=(
                "Would you like me to arrange a viewing for property 346?"
            ),
        ),
        LLMMessage(
            role="user",
            content="For now I could also consider Yeka.",
        ),
        LLMMessage(role="assistant", content="Noted."),
    ]
    fake = FakeLLMClient(
        [text_response("What would you like to check about that listing?")]
    )

    result = run_agent(
        "conv-compaction",
        "Can you tell me more about that one?",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
        context_limits=ConversationContextLimits(
            max_history_messages=2,
            max_context_tokens=2000,
        ),
    )

    assert result.outcome == "completed"
    request = fake.requests[0]
    prompt = request.system_prompt
    assert "Conversation summary" in prompt
    assert "- location: Bole" in prompt
    assert "bathrooms: 2" in prompt
    assert "amenities: parking, balcony" in prompt
    assert "I prefer a quiet place" in prompt
    assert "property 346" in prompt
    assert "arrange a viewing" in prompt
    history_contents = [
        message.content
        for message in request.history
        if hasattr(message, "content")
    ]
    assert old_message not in history_contents
    assert history_contents == [
        "For now I could also consider Yeka.",
        "Noted.",
        "Can you tell me more about that one?",
    ]
    # Persisted history stays complete even though the prompt is compacted.
    assert len(preference_store.messages["conv-compaction"]) == 6


def test_runtime_compaction_summary_applies_latest_requirement_corrections(
    preference_store,
):
    preference_store.preferences["conv-compaction-correction"] = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
    )
    preference_store.messages["conv-compaction-correction"] = [
        LLMMessage(
            role="user",
            content=(
                "I need a rental apartment in Bole with 2 bathrooms, "
                "parking and a balcony."
            ),
        ),
        LLMMessage(role="assistant", content="Got it."),
    ]
    fake = FakeLLMClient([text_response("Updated.")])

    result = run_agent(
        "conv-compaction-correction",
        "Actually I need 1 bathroom, and remove the parking and balcony "
        "requirements.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
        context_limits=ConversationContextLimits(
            max_history_messages=0,
            max_context_tokens=2400,
        ),
    )

    assert result.outcome == "completed"
    prompt = fake.requests[0].system_prompt
    assert "bathrooms: 1" in prompt
    assert "bathrooms: 2" not in prompt
    assert "amenities: parking" not in prompt
    assert "amenities: balcony" not in prompt


def test_runtime_explicit_correction_and_removal_update_only_named_fields(
    preference_store,
):
    preference_store.preferences["conv-correct"] = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        max_budget_etb=50_000,
    )
    fake = FakeLLMClient([text_response("Updated your preferences.")])

    result = run_agent(
        "conv-correct",
        "Actually I meant Yeka, not Bole, and remove the bedroom preference.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert preference_store.preferences["conv-correct"] == PreferenceValues(
        area="Yeka",
        listing_type="rent",
        property_type="apartment",
        max_budget_etb=50_000,
    )
    prompt = fake.requests[0].system_prompt
    assert "- area: Yeka" in prompt
    assert "- area: Bole" not in prompt
    assert "- bedrooms:" not in prompt
    assert "- listing_type: rent" in prompt


def test_runtime_ambiguous_preference_update_clarifies_without_persisting(
    preference_store,
):
    current = PreferenceValues(area="Bole", bedrooms=2)
    preference_store.preferences["conv-ambiguous"] = current
    fake = FakeLLMClient([])

    result = run_agent(
        "conv-ambiguous",
        "I need 2 or 3 bedrooms.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert result.reply == "How many bedrooms would you prefer?"
    assert fake.requests == []
    assert preference_store.preferences["conv-ambiguous"] == current


def test_runtime_temporary_context_applies_only_to_current_request(
    preference_store,
):
    current = PreferenceValues(
        area="Yeka",
        listing_type="rent",
        property_type="apartment",
        max_budget_etb=50_000,
    )
    preference_store.preferences["conv-temporary"] = current
    captured_contexts = []
    fake = FakeLLMClient(
        [
            tool_response(
                ToolCall(
                    id="call-1",
                    name="search_properties",
                    arguments={"limit": 5},
                )
            ),
            text_response("Search completed."),
        ]
    )

    result = run_agent(
        "conv-temporary",
        "For now I need a 2 bedroom place in Bole under 40k.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(captured_contexts),
    )

    assert result.outcome == "completed"
    assert preference_store.preferences["conv-temporary"] == current
    assert captured_contexts[0].preferences == PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        max_budget_etb=40_000,
    )
    prompt = fake.requests[0].system_prompt
    assert "- area: Yeka" in prompt
    assert "Temporary context for this request" in prompt
    assert "- area: Bole" in prompt.split(
        "Temporary context for this request",
        1,
    )[1]


def test_runtime_summary_compaction_keeps_conversations_isolated(
    preference_store,
):
    preference_store.preferences["conv-iso-a"] = PreferenceValues(area="Bole")
    preference_store.preferences["conv-iso-b"] = PreferenceValues(area="Yeka")
    preference_store.messages["conv-iso-a"] = [
        LLMMessage(role="user", content="Check property 111 in Bole."),
        LLMMessage(role="assistant", content="Okay."),
    ]
    preference_store.messages["conv-iso-b"] = [
        LLMMessage(role="user", content="Check property 222 in Yeka."),
        LLMMessage(role="assistant", content="Okay."),
    ]
    client_a = FakeLLMClient([text_response("Checking A.")])
    run_agent(
        "conv-iso-a",
        "What next?",
        client=client_a,
        session_factory=session_factory,
        tool_registry=search_registry(),
        context_limits=ConversationContextLimits(
            max_history_messages=0,
            max_context_tokens=2000,
        ),
    )
    client_b = FakeLLMClient([text_response("Checking B.")])
    run_agent(
        "conv-iso-b",
        "What next?",
        client=client_b,
        session_factory=session_factory,
        tool_registry=search_registry(),
        context_limits=ConversationContextLimits(
            max_history_messages=0,
            max_context_tokens=2000,
        ),
    )

    prompt_a = client_a.requests[0].system_prompt
    prompt_b = client_b.requests[0].system_prompt
    assert "- location: Bole" in prompt_a
    assert "property 111" in prompt_a
    assert "Yeka" not in prompt_a
    assert "property 222" not in prompt_a
    assert "- location: Yeka" in prompt_b
    assert "property 222" in prompt_b
    assert "Bole" not in prompt_b
    assert "property 111" not in prompt_b
