"""Unit tests for runtime grounding integration."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
from pydantic import BaseModel, ConfigDict

from app.agent import runtime
from app.agent.runtime import _SAFE_REPLIES, run_agent
from app.agent.tools import (
    RegisteredTool,
    ToolExecutionError,
    ToolRegistry,
)
from app.llm.client import (
    LLMMessage,
    LLMResponse,
    LLMToolCallMessage,
    LLMToolResultMessage,
    ToolCall,
    ToolResult,
)
from app.llm.fake import FakeLLMClient
from app.preferences import PreferenceValues


P346_SUMMARY = {
    "id": 346,
    "title": "SYNTH-001 | 2-bedroom apartment with balcony",
    "listing_type": "rent",
    "property_type": "apartment",
    "area": {"id": 91, "name": "Bole"},
    "price_etb": 55000,
    "price_period": "month",
    "bedrooms": 2,
    "bathrooms": 2,
    "size_sqm": 95.0,
    "furnished": True,
    "status": "available",
}


def search_payload():
    return {
        "count": 1,
        "limit": 20,
        "resolved_area": {
            "raw": "Bole",
            "area_id": 91,
            "canonical_name": "Bole",
            "matched_alias": None,
        },
        "properties": [deepcopy(P346_SUMMARY)],
    }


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
    trace_id = "trace-grounding-test"


class _RuntimeRecorder:
    def __init__(self) -> None:
        self.history: list = []
        self.appended: list = []
        self.created: dict | None = None
        self.finished: dict | None = None
        self.preferences = PreferenceValues()
        self.saved_preferences: list[dict] = []


@pytest.fixture()
def runtime_state(monkeypatch):
    state = _RuntimeRecorder()

    def fake_load_messages(session, conversation_id):
        return list(state.history)

    def fake_append_message(session, conversation_id, message):
        state.appended.append(message)
        return message

    def fake_create_turn_trace(session, *, conversation_id, user_message):
        state.created = {
            "conversation_id": conversation_id,
            "user_message": user_message,
        }
        return _FakeTrace()

    def fake_finish_turn_trace(session, trace_id, **kwargs):
        state.finished = {"trace_id": trace_id, **kwargs}
        return None

    def fake_load_preferences(session, conversation_id):
        return state.preferences

    def fake_save_preferences(session, conversation_id, changes):
        state.saved_preferences.append(dict(changes))
        state.preferences = PreferenceValues(
            **{**state.preferences.as_dict(), **changes}
        )
        return state.preferences

    def fake_get_latest_consent(session, *, conversation_id, purpose):
        return None

    monkeypatch.setattr(runtime, "load_messages", fake_load_messages)
    monkeypatch.setattr(runtime, "append_message", fake_append_message)
    monkeypatch.setattr(runtime, "create_turn_trace", fake_create_turn_trace)
    monkeypatch.setattr(runtime, "finish_turn_trace", fake_finish_turn_trace)
    monkeypatch.setattr(runtime, "load_preferences", fake_load_preferences)
    monkeypatch.setattr(runtime, "save_preferences", fake_save_preferences)
    monkeypatch.setattr(
        runtime,
        "get_latest_consent",
        fake_get_latest_consent,
    )
    return state


def session_factory():
    return _FakeSession()


class _SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area: str | None = None
    limit: int = 5


def search_registry(handler=None):
    def default_handler(arguments, context):
        return search_payload()

    registry = ToolRegistry(allowed_tools={"search_properties"})
    registry.register(
        RegisteredTool(
            name="search_properties",
            description="Search test properties.",
            arguments_model=_SearchArgs,
            handler=handler or default_handler,
        )
    )
    return registry


def text_response(content):
    return LLMResponse(content=content, model="fake-model")


def tool_response(*calls):
    return LLMResponse(
        content="",
        model="fake-model",
        tool_calls=list(calls),
    )


def call(name="search_properties", arguments=None, call_id="call-1"):
    return ToolCall(
        id=call_id,
        name=name,
        arguments=arguments if arguments is not None else {"area": "Bole"},
    )


def grounding_record(state: _RuntimeRecorder) -> dict:
    assert state.finished is not None
    records = [
        item
        for item in state.finished["errors"]
        if item.get("code") == "grounding"
    ]
    assert len(records) == 1
    return records[0]


def persisted_assistant_messages(state: _RuntimeRecorder) -> list[str]:
    return [
        message.content
        for message in state.appended
        if isinstance(message, LLMMessage) and message.role == "assistant"
    ]


def test_grounded_tool_response_is_returned_and_persisted(runtime_state):
    reply = (
        "Property 346 is a 2-bedroom apartment in Bole renting for 55,000 ETB "
        "per month."
    )
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(reply),
        ]
    )

    result = run_agent(
        "conv-grounded",
        "Find a rental in Bole.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert result.reply == reply
    assert persisted_assistant_messages(runtime_state) == [reply]
    assert runtime_state.finished["assistant_response"] == reply
    assert runtime_state.finished["tool_results"][0]["result"]["status"] == "ok"

    record = grounding_record(runtime_state)
    assert record["status"] == "passed"
    assert record["grounded"] is True
    assert record["claim_count"] > 0
    assert record["supported_count"] > 0
    assert record["contradicted_count"] == 0
    assert record["unsupported_count"] == 0
    assert record["violations"] == []


def test_contradicted_reply_is_replaced_with_safe_fallback(runtime_state):
    unsafe_reply = "Property 346 rents for 60,000 ETB per month."
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(unsafe_reply),
        ]
    )

    result = run_agent(
        "conv-contradicted",
        "Find a rental in Bole.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    safe_reply = _SAFE_REPLIES["grounding_violation"]
    assert result.outcome == "completed"
    assert result.reply == safe_reply
    assert "60,000" not in result.reply
    assert persisted_assistant_messages(runtime_state) == [safe_reply]
    assert runtime_state.finished["assistant_response"] == safe_reply

    record = grounding_record(runtime_state)
    assert record["status"] == "blocked"
    assert record["grounded"] is False
    assert record["contradicted_count"] >= 1
    assert any(
        violation["field"] == "price_etb"
        and violation["status"] == "contradicted"
        and violation["property_id"] == 346
        and violation["claimed_value"] == 60000
        and violation["evidence"] == 55000
        for violation in record["violations"]
    )


def test_no_tool_property_claim_is_blocked(runtime_state):
    unsafe_reply = "Property 346 costs 55,000 ETB per month."
    fake = FakeLLMClient([text_response(unsafe_reply)])

    result = run_agent(
        "conv-no-tool-claim",
        "Tell me about property 346.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    safe_reply = _SAFE_REPLIES["grounding_violation"]
    assert result.outcome == "completed"
    assert result.reply == safe_reply
    assert persisted_assistant_messages(runtime_state) == [safe_reply]
    assert runtime_state.finished["tool_results"] == []

    record = grounding_record(runtime_state)
    assert record["status"] == "blocked"
    assert record["grounded"] is False
    assert record["unsupported_count"] >= 1
    assert any(
        violation["field"] == "price_etb"
        and violation["status"] == "unsupported"
        and violation["reason"] == "no_property_tool_result"
        for violation in record["violations"]
    )


def test_no_tool_conversational_reply_without_claims_passes(runtime_state):
    reply = "Hello! How can I help with your property search?"
    fake = FakeLLMClient([text_response(reply)])

    result = run_agent(
        "conv-greeting",
        "Hello",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    assert result.outcome == "completed"
    assert result.reply == reply
    assert persisted_assistant_messages(runtime_state) == [reply]
    assert runtime_state.finished["assistant_response"] == reply

    record = grounding_record(runtime_state)
    assert record["status"] == "passed"
    assert record["grounded"] is True
    assert record["claim_count"] == 0
    assert record["violations"] == []


def test_previous_turn_tool_results_are_not_current_turn_evidence(runtime_state):
    runtime_state.history = [
        LLMMessage(role="user", content="Find a rental in Bole."),
        LLMToolCallMessage(tool_calls=[call(call_id="previous-call")]),
        LLMToolResultMessage(
            tool_results=[
                ToolResult(
                    call_id="previous-call",
                    name="search_properties",
                    result={"status": "ok", "data": search_payload()},
                )
            ]
        ),
        LLMMessage(
            role="assistant",
            content="Property 346 rents for 55,000 ETB per month.",
        ),
    ]
    unsafe_reply = "Property 346 rents for 55,000 ETB per month."
    fake = FakeLLMClient([text_response(unsafe_reply)])

    result = run_agent(
        "conv-history-isolation",
        "Repeat that price.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    safe_reply = _SAFE_REPLIES["grounding_violation"]
    assert result.reply == safe_reply
    assert persisted_assistant_messages(runtime_state) == [safe_reply]
    assert runtime_state.finished["tool_results"] == []

    record = grounding_record(runtime_state)
    assert record["status"] == "blocked"
    assert record["grounded"] is False
    assert any(
        violation["field"] == "price_etb"
        and violation["status"] == "unsupported"
        and violation["reason"] == "no_property_tool_result"
        for violation in record["violations"]
    )


def test_error_tool_results_are_not_used_as_evidence(runtime_state):
    def failing_handler(arguments, context):
        raise ToolExecutionError("upstream_error", "Tool unavailable.")

    unsafe_reply = "Property 346 rents for 55,000 ETB per month."
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(unsafe_reply),
        ]
    )

    result = run_agent(
        "conv-error-tool",
        "Find a rental in Bole.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(handler=failing_handler),
    )

    safe_reply = _SAFE_REPLIES["grounding_violation"]
    assert result.reply == safe_reply
    assert runtime_state.finished["tool_results"][0]["result"]["status"] == "error"
    assert persisted_assistant_messages(runtime_state) == [safe_reply]

    record = grounding_record(runtime_state)
    assert record["status"] == "blocked"
    assert any(
        violation["field"] == "price_etb"
        and violation["status"] == "unsupported"
        and violation["reason"] == "no_property_tool_result"
        for violation in record["violations"]
    )


def test_only_successful_current_turn_results_are_passed_to_checker(
    runtime_state, monkeypatch
):
    captured = []
    real_check_grounding = runtime.check_grounding

    def spy_check_grounding(reply, tool_results):
        captured.append(list(tool_results))
        return real_check_grounding(reply, tool_results)

    class _SecondArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

    def failing_handler(arguments, context):
        raise ToolExecutionError("upstream_error", "Tool unavailable.")

    registry = ToolRegistry(
        allowed_tools={"search_properties", "failing_tool"}
    )
    registry.register(
        RegisteredTool(
            name="search_properties",
            description="Search test properties.",
            arguments_model=_SearchArgs,
            handler=lambda arguments, context: search_payload(),
        )
    )
    registry.register(
        RegisteredTool(
            name="failing_tool",
            description="Fail safely.",
            arguments_model=_SecondArgs,
            handler=failing_handler,
        )
    )
    monkeypatch.setattr(runtime, "check_grounding", spy_check_grounding)
    fake = FakeLLMClient(
        [
            tool_response(
                call("search_properties", {"area": "Bole"}, "call-ok"),
                call("failing_tool", {}, "call-error"),
            ),
            text_response("Search completed."),
        ]
    )

    result = run_agent(
        "conv-filter-evidence",
        "Search for a property.",
        client=fake,
        session_factory=session_factory,
        tool_registry=registry,
    )

    assert result.reply == "Search completed."
    assert len(captured) == 1
    assert len(captured[0]) == 1
    assert captured[0][0]["call_id"] == "call-ok"
    assert captured[0][0]["result"]["status"] == "ok"


def test_checker_failure_fails_closed_without_leaking_details(
    runtime_state, monkeypatch
):
    def broken_checker(reply, tool_results):
        raise RuntimeError("secret checker failure details")

    monkeypatch.setattr(runtime, "check_grounding", broken_checker)
    fake = FakeLLMClient([text_response("Hello there.")])

    result = run_agent(
        "conv-checker-error",
        "Hello",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(),
    )

    safe_reply = _SAFE_REPLIES["grounding_violation"]
    assert result.reply == safe_reply
    assert persisted_assistant_messages(runtime_state) == [safe_reply]
    assert "secret checker failure details" not in json.dumps(
        runtime_state.finished
    )

    record = grounding_record(runtime_state)
    assert record["status"] == "error"
    assert record["grounded"] is False
    assert record["violations"] == []


def _no_match_payload(*, reason="strict_filters_no_match", alternatives=None):
    return {
        "match_status": "no_match",
        "no_match_reason": reason,
        "message": "No listings match all requested criteria.",
        "applied_filters": {"area": "Bole"},
        "count": 0,
        "limit": 20,
        "resolved_area": None,
        "properties": [],
        "alternatives": alternatives or [],
    }


def test_no_match_reply_without_property_claims_passes_grounding(runtime_state):
    reply = "No listings match all requested criteria."
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(reply),
        ]
    )

    result = run_agent(
        "conv-no-match",
        "Find a rental in Bole under 10,000 ETB.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(
            handler=lambda arguments, context: _no_match_payload()
        ),
    )

    assert result.outcome == "completed"
    assert result.reply == reply
    record = grounding_record(runtime_state)
    assert record["status"] == "passed"
    assert record["grounded"] is True
    assert record["violations"] == []


def test_insufficient_evidence_reply_passes_grounding(runtime_state):
    reply = (
        "The available listing data cannot verify the quiet requirement, "
        "so I cannot confirm matching properties."
    )
    insufficient = {
        "match_status": "insufficient_evidence",
        "no_match_reason": "unsupported_descriptive_requirement",
        "message": (
            "The available listing data cannot verify the requirement."
        ),
        "applied_filters": {"area": "Bole"},
        "count": 0,
        "limit": 20,
        "resolved_area": None,
        "properties": [],
        "alternatives": [],
    }
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(reply),
        ]
    )

    result = run_agent(
        "conv-insufficient",
        "Find a quiet home in Bole.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(
            handler=lambda arguments, context: insufficient
        ),
    )

    assert result.outcome == "completed"
    assert result.reply == reply
    record = grounding_record(runtime_state)
    assert record["status"] == "passed"
    assert record["grounded"] is True


def test_no_match_in_requested_area_with_alternative_is_grounded(runtime_state):
    alternative_property = deepcopy(P346_SUMMARY)
    alternative_property["area"] = {"id": 94, "name": "Gulele"}
    reply = (
        "Congratulations on your wedding! I couldn't find a rental house in "
        "Bole right now. As an alternative, Property 346 is in Gulele at "
        "55,000 ETB per month."
    )
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(reply),
        ]
    )

    result = run_agent(
        "conv-wedding-typo",
        "hey there i got married today and im looking for hoem to live you to "
        "rent aounf bole",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(
            handler=lambda arguments, context: _no_match_payload(
                alternatives=[
                    {
                        "is_match": False,
                        "relaxed_filter": "area",
                        "unmet_requirements": ["area=Bole"],
                        "explanation": "Alternative in a different area.",
                        "property": alternative_property,
                    }
                ]
            )
        ),
    )

    assert result.outcome == "completed"
    assert result.reply == reply
    assert runtime_state.preferences.area == "Bole"
    record = grounding_record(runtime_state)
    assert record["status"] == "passed"
    assert record["grounded"] is True
    assert record["violations"] == []


def test_repeated_legacy_fallback_is_replaced_with_grounded_summary(runtime_state):
    legacy_fallback = (
        "I couldn’t verify one or more property details in that answer, so I "
        "won’t repeat them. Please ask me to check the listing again or "
        "request a human agent."
    )
    alternatives = [
        {
            "is_match": False,
            "relaxed_filter": "area",
            "unmet_requirements": ["area"],
            "explanation": "Alternative in a different area.",
            "property": deepcopy(P346_SUMMARY),
        }
    ]
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(legacy_fallback),
        ]
    )

    result = run_agent(
        "conv-repeated-fallback",
        "list of houses around bole",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(
            handler=lambda arguments, context: _no_match_payload(
                alternatives=alternatives
            )
        ),
    )

    assert result.outcome == "completed"
    assert result.reply != legacy_fallback
    assert "Property 346" in result.reply
    assert "alternatives, not exact matches" in result.reply
    assert runtime_state.finished["assistant_response"] == result.reply
    assert any(
        error.get("code") == "repeated_fallback_replaced"
        for error in runtime_state.finished["errors"]
    )
    record = grounding_record(runtime_state)
    assert record["status"] == "passed"
    assert record["grounded"] is True
    assert record["violations"] == []


def test_alternative_property_is_grounded_but_not_a_match(runtime_state):
    reply = (
        "Property 346 is not a match, but it is shown as an alternative at "
        "55,000 ETB per month."
    )
    alternatives = [
        {
            "is_match": False,
            "relaxed_filter": "max_price",
            "unmet_requirements": ["max_price"],
            "explanation": "Alternative — does not satisfy max_price.",
            "property": deepcopy(P346_SUMMARY),
        }
    ]
    fake = FakeLLMClient(
        [
            tool_response(call()),
            text_response(reply),
        ]
    )

    result = run_agent(
        "conv-alternative",
        "Find a rental apartment in Bole under 50,000 ETB.",
        client=fake,
        session_factory=session_factory,
        tool_registry=search_registry(
            handler=lambda arguments, context: _no_match_payload(
                alternatives=alternatives
            )
        ),
    )

    assert result.outcome == "completed"
    assert result.reply == reply
    record = grounding_record(runtime_state)
    assert record["status"] == "passed"
    assert record["grounded"] is True
    assert record["contradicted_count"] == 0
    assert record["unsupported_count"] == 0
