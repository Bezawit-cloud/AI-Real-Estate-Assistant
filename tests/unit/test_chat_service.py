"""Focused unit tests for the shared chat service."""

from __future__ import annotations

from dataclasses import asdict, fields

import pytest

from app import chat_service as chat_service_module
from app.agent import runtime
from app.agent.runtime import AgentResult
from app.chat_service import (
    MAX_CONVERSATION_ID_LENGTH,
    MAX_MESSAGE_LENGTH,
    ChatResponse,
    ChatService,
    get_chat_service,
)
from app.llm.client import LLMProviderError
from app.llm.fake import FakeLLMClient
from app.preferences import (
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
    trace_id = "trace-chat-service"


class _RuntimeRecorder:
    def __init__(self) -> None:
        self.messages: list = []
        self.finished: dict | None = None


@pytest.fixture()
def runtime_recorder(monkeypatch):
    recorder = _RuntimeRecorder()

    def load_messages(session, conversation_id):
        return []

    def append_message(session, conversation_id, message):
        recorder.messages.append(message)
        return message

    def create_turn_trace(session, *, conversation_id, user_message):
        return _FakeTrace()

    def finish_turn_trace(session, trace_id, **kwargs):
        recorder.finished = {"trace_id": trace_id, **kwargs}
        return None

    def load_preferences(session, conversation_id):
        return PreferenceValues()

    def save_preferences(session, conversation_id, changes):
        return PreferenceValues(**changes)

    def get_latest_consent(session, *, conversation_id, purpose):
        return None

    monkeypatch.setattr(runtime, "load_messages", load_messages)
    monkeypatch.setattr(runtime, "append_message", append_message)
    monkeypatch.setattr(runtime, "create_turn_trace", create_turn_trace)
    monkeypatch.setattr(runtime, "finish_turn_trace", finish_turn_trace)
    monkeypatch.setattr(runtime, "load_preferences", load_preferences)
    monkeypatch.setattr(runtime, "save_preferences", save_preferences)
    monkeypatch.setattr(runtime, "get_latest_consent", get_latest_consent)
    return recorder


def session_factory():
    return _FakeSession()


def test_service_delegates_to_run_agent_and_returns_only_safe_fields(
    monkeypatch,
):
    captured = {}
    expected_client = object()
    expected_factory = object()

    def fake_run_agent(
        conversation_id,
        user_message,
        *,
        client,
        session_factory,
    ):
        captured.update(
            conversation_id=conversation_id,
            user_message=user_message,
            client=client,
            session_factory=session_factory,
        )
        return AgentResult(
            conversation_id=conversation_id,
            reply="Hello from Homely AI.",
            trace_id="trace-internal",
            outcome="completed",
            iterations=2,
        )

    monkeypatch.setattr(chat_service_module, "run_agent", fake_run_agent)
    service = ChatService(
        client=expected_client,
        session_factory=expected_factory,
    )

    response = service.handle_message("  web-123  ", "  Hello  ")

    assert captured == {
        "conversation_id": "web-123",
        "user_message": "  Hello  ",
        "client": expected_client,
        "session_factory": expected_factory,
    }
    assert response == ChatResponse(
        conversation_id="web-123",
        reply="Hello from Homely AI.",
        outcome="completed",
    )
    assert [field.name for field in fields(ChatResponse)] == [
        "conversation_id",
        "reply",
        "outcome",
    ]
    assert asdict(response) == {
        "conversation_id": "web-123",
        "reply": "Hello from Homely AI.",
        "outcome": "completed",
    }
    assert not hasattr(response, "trace_id")
    assert not hasattr(response, "iterations")


@pytest.mark.parametrize(
    "conversation_id",
    [
        "",
        "   ",
        "web 123",
        "web/123",
        "web\n123",
        "x" * (MAX_CONVERSATION_ID_LENGTH + 1),
    ],
)
def test_invalid_conversation_ids_are_rejected(
    monkeypatch,
    conversation_id,
):
    called = False

    def fake_run_agent(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("run_agent should not be called")

    monkeypatch.setattr(chat_service_module, "run_agent", fake_run_agent)
    service = ChatService(client=object())

    with pytest.raises(ValueError, match="conversation_id"):
        service.handle_message(conversation_id, "Hello")

    assert called is False


@pytest.mark.parametrize(
    "user_message",
    [
        "",
        "   ",
        "x" * (MAX_MESSAGE_LENGTH + 1),
    ],
)
def test_invalid_user_messages_are_rejected(monkeypatch, user_message):
    called = False

    def fake_run_agent(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("run_agent should not be called")

    monkeypatch.setattr(chat_service_module, "run_agent", fake_run_agent)
    service = ChatService(client=object())

    with pytest.raises(ValueError, match="user_message"):
        service.handle_message("web-123", user_message)

    assert called is False


def test_default_gemini_client_is_lazy_and_reused(monkeypatch):
    created_clients = []
    seen_clients = []

    class _StubGeminiClient:
        def __init__(self) -> None:
            created_clients.append(self)

    def fake_run_agent(
        conversation_id,
        user_message,
        *,
        client,
        session_factory,
    ):
        seen_clients.append(client)
        return AgentResult(
            conversation_id=conversation_id,
            reply="ok",
            trace_id=None,
            outcome="completed",
            iterations=1,
        )

    monkeypatch.setattr(
        chat_service_module,
        "GeminiLLMClient",
        _StubGeminiClient,
    )
    monkeypatch.setattr(chat_service_module, "run_agent", fake_run_agent)
    service = ChatService(session_factory=session_factory)

    assert created_clients == []

    service.handle_message("web-123", "Hello")
    service.handle_message("web-123", "Another question")

    assert len(created_clients) == 1
    assert seen_clients == [created_clients[0], created_clients[0]]


def test_client_creation_failure_returns_safe_provider_error(monkeypatch, caplog):
    secret = "secret-api-key-value"
    calls = 0

    def failing_factory():
        nonlocal calls
        calls += 1
        raise RuntimeError(secret)

    def fake_run_agent(*args, **kwargs):
        raise AssertionError("run_agent should not be called")

    monkeypatch.setattr(chat_service_module, "run_agent", fake_run_agent)
    service = ChatService(client_factory=failing_factory)

    response = service.handle_message("web-123", "Hello")

    assert response == ChatResponse(
        conversation_id="web-123",
        reply=(
            "I’m having trouble reaching the property service right now. "
            "Please try again shortly."
        ),
        outcome="provider_error",
    )
    assert secret not in response.reply
    assert secret not in caplog.text
    assert calls == 1


def test_client_creation_is_retried_after_failure(monkeypatch):
    fake_client = FakeLLMClient([])
    calls = 0

    def flaky_factory():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise LLMProviderError("missing key")
        return fake_client

    def fake_run_agent(
        conversation_id,
        user_message,
        *,
        client,
        session_factory,
    ):
        assert client is fake_client
        return AgentResult(
            conversation_id=conversation_id,
            reply="ok",
            trace_id=None,
            outcome="completed",
            iterations=1,
        )

    monkeypatch.setattr(chat_service_module, "run_agent", fake_run_agent)
    service = ChatService(client_factory=flaky_factory)

    first = service.handle_message("web-123", "Hello")
    second = service.handle_message("web-123", "Hello again")

    assert first.outcome == "provider_error"
    assert second.outcome == "completed"
    assert calls == 2


def test_unexpected_runtime_failure_returns_safe_service_error(
    monkeypatch,
    caplog,
):
    secret = "database-password-secret"

    def broken_run_agent(*args, **kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr(chat_service_module, "run_agent", broken_run_agent)
    service = ChatService(client=object())

    response = service.handle_message("web-123", "Hello")

    assert response == ChatResponse(
        conversation_id="web-123",
        reply=(
            "I’m having trouble completing that request right now. "
            "Please try again shortly."
        ),
        outcome="service_error",
    )
    assert secret not in response.reply
    assert secret not in caplog.text


def test_provider_failure_from_runtime_returns_safe_reply(runtime_recorder):
    fake_client = FakeLLMClient(
        [LLMProviderError("provider secret credentials")]
    )
    service = ChatService(
        client=fake_client,
        session_factory=session_factory,
    )

    response = service.handle_message("web-123", "Hello")

    assert response == ChatResponse(
        conversation_id="web-123",
        reply=(
            "I’m having trouble reaching the property service right now. "
            "Please try again shortly."
        ),
        outcome="provider_error",
    )
    assert "secret" not in response.reply
    assert len(fake_client.requests) == 1
    assert runtime_recorder.finished is not None
    assert runtime_recorder.finished["outcome"] == "provider_error"


def test_existing_preference_behavior_is_preserved(runtime_recorder):
    fake_client = FakeLLMClient([])
    service = ChatService(
        client=fake_client,
        session_factory=session_factory,
    )

    response = service.handle_message("web-123", "Make it cheaper")

    assert response == ChatResponse(
        conversation_id="web-123",
        reply=RELATIVE_BUDGET_CLARIFICATION,
        outcome="completed",
    )
    assert fake_client.requests == []


def test_get_chat_service_returns_shared_instance(monkeypatch):
    monkeypatch.setattr(chat_service_module, "_default_service", None)

    first = get_chat_service()
    second = get_chat_service()

    assert first is second
    assert isinstance(first, ChatService)
    assert first._client is None
