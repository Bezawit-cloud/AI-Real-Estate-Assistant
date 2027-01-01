"""Unit tests for conversation context windowing and token budgeting."""

from __future__ import annotations

import pytest

from app.context import (
    ContextBudgetExceeded,
    ConversationContextLimits,
    build_context_window,
    estimate_history_tokens,
    estimate_request_tokens,
)
from app.llm.client import (
    LLMMessage,
    LLMToolCallMessage,
    LLMToolResultMessage,
    ToolCall,
    ToolResult,
)


def _user(content: str) -> LLMMessage:
    return LLMMessage(role="user", content=content)


def _assistant(content: str) -> LLMMessage:
    return LLMMessage(role="assistant", content=content)


def test_recent_messages_are_retained_and_old_messages_excluded():
    history = [
        _user("Old question one."),
        _assistant("Old answer one."),
        _user("Recent question two."),
        _assistant("Recent answer two."),
        _user("Current question."),
    ]

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=2,
            max_context_tokens=2000,
        ),
    )

    contents = [message.content for message in window.messages]
    assert contents == [
        "Recent question two.",
        "Recent answer two.",
        "Current question.",
    ]
    assert window.dropped_messages == 2
    assert window.messages[-1].content == "Current question."


def test_current_user_message_is_preserved_when_history_is_trimmed():
    history = [
        _user("Old question."),
        _assistant("Old answer."),
        _user("Current question with a unique marker."),
    ]

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=0,
            max_context_tokens=2000,
        ),
    )

    assert [message.content for message in window.messages] == [
        "Current question with a unique marker."
    ]
    assert window.dropped_messages == 2


def test_tool_call_and_result_pairs_remain_valid_in_window():
    call = LLMToolCallMessage(
        tool_calls=[
            ToolCall(
                id="call-1",
                name="search_properties",
                arguments={"area": "Bole"},
            )
        ]
    )
    result = LLMToolResultMessage(
        tool_results=[
            ToolResult(
                call_id="call-1",
                name="search_properties",
                result={"status": "ok", "data": {"properties": []}},
            )
        ]
    )
    history = [
        _user("Old turn."),
        _assistant("Old answer."),
        _user("Find a property."),
        call,
        result,
        _assistant("No homes found."),
        _user("Current question."),
    ]

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=4,
            max_context_tokens=2000,
        ),
    )

    assert [type(message).__name__ for message in window.messages] == [
        "LLMMessage",
        "LLMToolCallMessage",
        "LLMToolResultMessage",
        "LLMMessage",
        "LLMMessage",
    ]
    assert isinstance(window.messages[1], LLMToolCallMessage)
    assert isinstance(window.messages[2], LLMToolResultMessage)
    assert window.messages[1].tool_calls[0].id == (
        window.messages[2].tool_results[0].call_id
    )
    assert window.messages[0].content == "Find a property."
    assert window.messages[-1].content == "Current question."


def test_orphan_tool_messages_are_removed_before_model_context():
    orphan = LLMToolResultMessage(
        tool_results=[
            ToolResult(
                call_id="missing-call",
                name="search_properties",
                result={"status": "ok", "data": {}},
            )
        ]
    )
    history = [
        orphan,
        _user("Recent question."),
        _assistant("Recent answer."),
        _user("Current question."),
    ]

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=10,
            max_context_tokens=2000,
        ),
    )

    assert all(
        not isinstance(message, LLMToolResultMessage)
        for message in window.messages
    )
    assert [message.content for message in window.messages] == [
        "Recent question.",
        "Recent answer.",
        "Current question.",
    ]


def test_oversized_historical_turn_is_excluded_safely():
    current = _user("Short current question.")
    recent_history = [
        _user("Recent short question."),
        _assistant("Recent short answer."),
    ]
    base = estimate_request_tokens(
        system_prompt="System instructions.",
        history=[*recent_history, current],
    )
    history = [
        _user("x" * 5000),
        _assistant("Oversized old answer."),
        *recent_history,
        current,
    ]

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=10,
            max_context_tokens=base + 5,
        ),
    )

    assert [message.content for message in window.messages] == [
        "Recent short question.",
        "Recent short answer.",
        "Short current question.",
    ]
    assert window.estimated_tokens <= base + 5


def test_context_estimate_stays_within_configured_budget():
    history = [_user(f"Question {index}") for index in range(10)]
    current = _user("Current question.")
    base = estimate_request_tokens(
        system_prompt="System instructions.",
        history=[current],
    )
    budget = base + estimate_history_tokens(history[:4])

    window = build_context_window(
        [*history, current],
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=10,
            max_context_tokens=budget,
        ),
    )

    assert window.estimated_tokens <= budget
    assert (
        estimate_request_tokens(
            system_prompt="System instructions.",
            history=window.messages,
        )
        == window.estimated_tokens
    )


def test_oversized_current_message_raises_deterministic_budget_error():
    history = [_user("x" * 5000)]

    with pytest.raises(ContextBudgetExceeded):
        build_context_window(
            history,
            system_prompt="System instructions.",
            limits=ConversationContextLimits(
                max_history_messages=10,
                max_context_tokens=50,
            ),
        )


def test_short_conversation_keeps_expected_history():
    history = [
        _user("Hello"),
        _assistant("Hello there."),
        _user("I am back"),
    ]

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(),
    )

    assert [message.content for message in window.messages] == [
        "Hello",
        "Hello there.",
        "I am back",
    ]
    assert window.dropped_messages == 0


def test_context_limits_load_from_environment_and_fallback_safely(monkeypatch):
    monkeypatch.setenv("LLM_CONTEXT_MAX_MESSAGES", "7")
    monkeypatch.setenv("LLM_CONTEXT_TOKEN_BUDGET", "2500")
    assert ConversationContextLimits.from_env() == ConversationContextLimits(
        max_history_messages=7,
        max_context_tokens=2500,
    )

    monkeypatch.setenv("LLM_CONTEXT_MAX_MESSAGES", "not-a-number")
    monkeypatch.setenv("LLM_CONTEXT_TOKEN_BUDGET", "-1")
    assert ConversationContextLimits.from_env() == ConversationContextLimits()


def test_context_limits_reject_invalid_values():
    with pytest.raises(ValueError):
        ConversationContextLimits(max_history_messages=-1)
    with pytest.raises(ValueError):
        ConversationContextLimits(max_context_tokens=0)


def test_summary_receives_only_dropped_history_and_keeps_recent_messages():
    history = [
        _user("Old question"),
        _assistant("Old answer"),
        _user("Recent question"),
        _assistant("Recent answer"),
        _user("Current question"),
    ]
    seen = []

    def summary_builder(dropped):
        seen.extend(message.content for message in dropped)
        return "Conversation summary: older requirements and property 346."

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=2,
            max_context_tokens=2000,
        ),
        summary_builder=summary_builder,
    )

    assert seen == ["Old question", "Old answer"]
    assert [message.content for message in window.messages] == [
        "Recent question",
        "Recent answer",
        "Current question",
    ]
    assert window.dropped_messages == 2
    assert window.summary == (
        "Conversation summary: older requirements and property 346."
    )
    assert window.effective_system_prompt == (
        "System instructions.\n\n"
        "Conversation summary: older requirements and property 346."
    )
    assert window.estimated_tokens <= 2000


def test_summary_builder_errors_are_ignored_safely():
    history = [
        _user("Old question"),
        _assistant("Old answer"),
        _user("Current question"),
    ]

    def failing_summary_builder(dropped):
        raise RuntimeError("summary failed")

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=0,
            max_context_tokens=2000,
        ),
        summary_builder=failing_summary_builder,
    )

    assert window.summary is None
    assert window.effective_system_prompt == "System instructions."
    assert [message.content for message in window.messages] == [
        "Current question"
    ]


def test_oversized_summary_is_omitted_before_recent_messages_are_dropped():
    recent = [
        _user("Recent question"),
        _assistant("Recent answer"),
    ]
    current = _user("Current question")
    base = estimate_request_tokens(
        system_prompt="System instructions.",
        history=[*recent, current],
    )
    history = [
        _user("Old question"),
        _assistant("Old answer"),
        *recent,
        current,
    ]

    window = build_context_window(
        history,
        system_prompt="System instructions.",
        limits=ConversationContextLimits(
            max_history_messages=10,
            max_context_tokens=base,
        ),
        summary_builder=lambda dropped: "x" * 5000,
    )

    assert window.summary is None
    assert window.effective_system_prompt == "System instructions."
    assert [message.content for message in window.messages] == [
        "Recent question",
        "Recent answer",
        "Current question",
    ]
    assert window.estimated_tokens <= base
