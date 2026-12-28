"""Integration tests for the Homely AI website chat API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.chat_service import ChatResponse, get_chat_service
from app.main import app
from app.web_sessions import (
    CHAT_SESSION_COOKIE_NAME,
    read_session_cookie,
)

SECRET = "t" * 48


class _RecordingChatService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.reply = "Hello from Homely AI."
        self.outcome = "completed"
        self.error: Exception | None = None
        self.return_different_conversation = False

    def handle_message(
        self,
        conversation_id: str,
        user_message: str,
    ) -> ChatResponse:
        self.calls.append((conversation_id, user_message))
        if self.error is not None:
            raise self.error
        return ChatResponse(
            conversation_id=(
                "web-different-conversation"
                if self.return_different_conversation
                else conversation_id
            ),
            reply=self.reply,
            outcome=self.outcome,
        )


@pytest.fixture()
def chat_env(monkeypatch):
    service = _RecordingChatService()
    monkeypatch.setenv("CHAT_SESSION_SECRET", SECRET)
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "50")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.delenv("CHAT_COOKIE_SECURE", raising=False)
    monkeypatch.setattr(
        chat_api,
        "_rate_limiter",
        chat_api.SlidingWindowRateLimiter(),
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        get_chat_service,
        lambda: service,
    )
    with TestClient(app) as client:
        yield client, service


def test_first_message_creates_conversation_and_sets_signed_httponly_cookie(
    chat_env,
):
    client, service = chat_env

    response = client.post("/api/chat/message", json={"message": "Hello"})

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"conversation_id", "reply", "outcome"}
    assert payload["conversation_id"].startswith("web-")
    assert payload["reply"] == "Hello from Homely AI."
    assert payload["outcome"] == "completed"
    assert service.calls == [(payload["conversation_id"], "Hello")]

    set_cookie = response.headers["set-cookie"]
    lowered = set_cookie.lower()
    assert f"{CHAT_SESSION_COOKIE_NAME}=" in set_cookie
    assert "httponly" in lowered
    assert "samesite=lax" in lowered
    assert "path=/api/chat" in lowered
    assert "max-age=" in lowered
    cookie_value = response.cookies[CHAT_SESSION_COOKIE_NAME]
    session = read_session_cookie(cookie_value, secret=SECRET)
    assert session is not None
    assert session.conversation_id == payload["conversation_id"]
    assert response.headers["cache-control"] == "no-store"


def test_follow_up_uses_conversation_bound_to_signed_cookie(chat_env):
    client, service = chat_env

    first = client.post("/api/chat/message", json={"message": "First"})
    second = client.post("/api/chat/message", json={"message": "Second"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["conversation_id"] == second.json()["conversation_id"]
    conversation_id = first.json()["conversation_id"]
    assert service.calls == [
        (conversation_id, "First"),
        (conversation_id, "Second"),
    ]


def test_new_browser_without_cookie_gets_a_different_conversation(chat_env):
    client, service = chat_env
    first = client.post("/api/chat/message", json={"message": "First"})
    assert first.status_code == 200

    with TestClient(app) as other_client:
        second = other_client.post(
            "/api/chat/message",
            json={"message": "Second"},
        )

    assert second.status_code == 200
    assert second.json()["conversation_id"] != first.json()["conversation_id"]
    assert service.calls[0][0] != service.calls[1][0]


def test_tampered_cookie_cannot_access_another_conversation(chat_env):
    client, service = chat_env
    first = client.post("/api/chat/message", json={"message": "Victim"})
    assert first.status_code == 200
    victim_conversation_id = first.json()["conversation_id"]
    cookie_value = first.cookies[CHAT_SESSION_COOKIE_NAME]
    tampered = cookie_value[:-1] + ("A" if cookie_value[-1] != "A" else "B")

    with TestClient(app) as attacker_client:
        attacker_client.cookies.set(CHAT_SESSION_COOKIE_NAME, tampered)
        response = attacker_client.post(
            "/api/chat/message",
            json={"message": "Attempt access"},
        )

    assert response.status_code == 200
    attack_conversation_id = response.json()["conversation_id"]
    assert attack_conversation_id != victim_conversation_id
    assert service.calls[-1] == (
        attack_conversation_id,
        "Attempt access",
    )


def test_body_supplied_conversation_id_is_rejected(chat_env):
    client, service = chat_env

    response = client.post(
        "/api/chat/message",
        json={
            "message": "Hello",
            "conversation_id": "web-victim-conversation",
        },
    )

    assert response.status_code == 422
    assert service.calls == []
    assert "set-cookie" not in response.headers


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": ""},
        {"message": "   \n\t"},
        {"message": 123},
        {"message": "x" * 4001},
    ],
)
def test_invalid_messages_are_rejected_before_service_call(chat_env, body):
    client, service = chat_env

    response = client.post("/api/chat/message", json=body)

    assert response.status_code == 422
    assert service.calls == []


def test_message_length_boundaries_are_accepted(chat_env):
    client, service = chat_env
    message = "x" * 4000

    response = client.post("/api/chat/message", json={"message": message})

    assert response.status_code == 200
    assert service.calls[0][1] == message


def test_rate_limit_returns_safe_429_without_calling_service(
    chat_env,
    monkeypatch,
):
    client, service = chat_env
    monkeypatch.setenv("CHAT_RATE_LIMIT_PER_MINUTE", "2")

    assert client.post(
        "/api/chat/message",
        json={"message": "One"},
    ).status_code == 200
    assert client.post(
        "/api/chat/message",
        json={"message": "Two"},
    ).status_code == 200

    response = client.post("/api/chat/message", json={"message": "Three"})

    assert response.status_code == 429
    assert response.json() == {
        "detail": "Too many chat requests. Please try again later."
    }
    assert int(response.headers["retry-after"]) >= 1
    assert len(service.calls) == 2


def test_missing_session_secret_returns_safe_503(chat_env, monkeypatch):
    client, service = chat_env
    monkeypatch.delenv("CHAT_SESSION_SECRET", raising=False)

    response = client.post("/api/chat/message", json={"message": "Hello"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Chat service is temporarily unavailable."
    }
    assert service.calls == []


def test_service_exception_returns_safe_503_without_leaking_details(
    chat_env,
    caplog,
):
    client, service = chat_env
    secret = "secret-database-password"
    service.error = RuntimeError(secret)

    response = client.post("/api/chat/message", json={"message": "Hello"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Chat service is temporarily unavailable."
    }
    assert secret not in response.text
    assert secret not in caplog.text
    assert "set-cookie" not in response.headers


def test_mismatched_service_conversation_returns_safe_503(chat_env):
    client, service = chat_env
    service.return_different_conversation = True

    response = client.post("/api/chat/message", json={"message": "Hello"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Chat service is temporarily unavailable."
    }
    assert "set-cookie" not in response.headers


def test_safe_service_outcome_is_returned_without_internal_fields(chat_env):
    client, service = chat_env
    service.reply = "The property service is unavailable right now."
    service.outcome = "provider_error"

    response = client.post("/api/chat/message", json={"message": "Hello"})

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"conversation_id", "reply", "outcome"}
    assert payload["reply"] == service.reply
    assert payload["outcome"] == "provider_error"
    assert CHAT_SESSION_COOKIE_NAME in response.cookies


def test_cookie_is_secure_outside_development(chat_env, monkeypatch):
    client, _service = chat_env
    monkeypatch.setenv("APP_ENV", "production")

    response = client.post("/api/chat/message", json={"message": "Hello"})

    assert response.status_code == 200
    assert "secure" in response.headers["set-cookie"].lower()
