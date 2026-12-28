"""Integration tests for the Telegram webhook and channel adapter."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.api import telegram as telegram_api
from app.channels.telegram import (
    SERVICE_ERROR_REPLY,
    UNSUPPORTED_MESSAGE_REPLY,
    TelegramAdapter,
    TelegramBotAPI,
    TelegramUpdateDeduplicator,
    telegram_conversation_id,
)
from app.chat_service import ChatResponse, ChatService, get_chat_service
from app.db.conversations import load_messages
from app.db.engine import engine
from app.db.models import Conversation, ConversationMessage
from app.llm.client import LLMResponse
from app.llm.fake import FakeLLMClient
from app.main import app

SECRET = "s" * 48
BOT_TOKEN = "123456:TEST-telegram-bot-token"
HEADER = "X-Telegram-Bot-Api-Secret-Token"


class _RecordingChatService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.error: Exception | None = None

    def handle_message(
        self,
        conversation_id: str,
        user_message: str,
    ) -> ChatResponse:
        self.calls.append((conversation_id, user_message))
        if self.error is not None:
            raise self.error
        return ChatResponse(
            conversation_id=conversation_id,
            reply=f"Reply to {user_message}",
            outcome="completed",
        )


def _update(
    *,
    update_id: int,
    chat_id: int = 1001,
    text: str | None = "Hello",
    **message_extra,
) -> dict:
    message = {
        "message_id": update_id,
        "from": {"id": chat_id, "is_bot": False},
        "chat": {"id": chat_id, "type": "private"},
        "date": 1_700_000_000,
        **message_extra,
    }
    if text is not None:
        message["text"] = text
    return {"update_id": update_id, "message": message}


class _FakeHTTPResponse:
    def __init__(self, status: int, payload) -> None:
        self.status = status
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self) -> bytes:
        return self._raw


@pytest.fixture()
def telegram_env(monkeypatch):
    service = _RecordingChatService()
    sent: list[dict] = []
    delivery = {"status": 200, "payload": {"ok": True, "result": {}}}

    def opener(request, *, timeout):
        sent.append(
            {
                "url": request.full_url,
                "body": json.loads(request.data),
            }
        )
        return _FakeHTTPResponse(
            delivery["status"],
            delivery["payload"],
        )

    bot_api = TelegramBotAPI(BOT_TOKEN, opener=opener)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", BOT_TOKEN)
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", SECRET)
    monkeypatch.setattr(
        telegram_api,
        "_update_deduplicator",
        TelegramUpdateDeduplicator(),
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        get_chat_service,
        lambda: service,
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        telegram_api.get_telegram_bot_api,
        lambda: bot_api,
    )
    with TestClient(app) as client:
        yield client, service, sent, delivery


def _post(client: TestClient, payload: dict, **headers):
    return client.post(
        "/api/telegram/webhook",
        json=payload,
        headers=headers,
    )


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {HEADER: ""},
        {HEADER: "wrong-secret"},
        {HEADER: SECRET + "x"},
    ],
)
def test_webhook_rejects_missing_or_invalid_secret(
    telegram_env,
    headers,
):
    client, service, sent, _delivery = telegram_env

    response = _post(client, _update(update_id=1), **headers)

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid webhook request."}
    assert SECRET not in response.text
    assert service.calls == []
    assert sent == []


def test_webhook_accepts_valid_secret_and_delivers_reply(telegram_env):
    client, service, sent, _delivery = telegram_env
    update = _update(update_id=10, chat_id=2002, text="Find a house")

    response = _post(client, update, **{HEADER: SECRET})

    assert response.status_code == 200
    assert response.json() == {"ok": True, "duplicate": False}
    conversation_id = telegram_conversation_id(
        2002,
        secret=BOT_TOKEN,
    )
    assert service.calls == [(conversation_id, "Find a house")]
    assert sent == [
        {
            "url": f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            "body": {
                "chat_id": 2002,
                "text": "Reply to Find a house",
            },
        }
    ]


def test_duplicate_webhook_delivery_is_processed_only_once(telegram_env):
    client, service, sent, _delivery = telegram_env
    headers = {HEADER: SECRET}

    first = _post(
        client,
        _update(update_id=20, chat_id=2003, text="First delivery"),
        **headers,
    )
    duplicate = _post(
        client,
        _update(update_id=20, chat_id=2003, text="Replayed with new text"),
        **headers,
    )

    assert first.status_code == 200
    assert first.json() == {"ok": True, "duplicate": False}
    assert duplicate.status_code == 200
    assert duplicate.json() == {"ok": True, "duplicate": True}
    assert service.calls == [
        (
            telegram_conversation_id(2003, secret=BOT_TOKEN),
            "First delivery",
        )
    ]
    assert len(sent) == 1


def test_webhook_isolates_conversations_between_telegram_chats(
    telegram_env,
):
    client, service, sent, _delivery = telegram_env
    headers = {HEADER: SECRET}

    assert _post(
        client,
        _update(update_id=30, chat_id=3001, text="From customer A"),
        **headers,
    ).status_code == 200
    assert _post(
        client,
        _update(update_id=31, chat_id=3002, text="From customer B"),
        **headers,
    ).status_code == 200

    conversation_a = telegram_conversation_id(3001, secret=BOT_TOKEN)
    conversation_b = telegram_conversation_id(3002, secret=BOT_TOKEN)
    assert conversation_a != conversation_b
    assert service.calls == [
        (conversation_a, "From customer A"),
        (conversation_b, "From customer B"),
    ]
    assert sent[0]["body"]["chat_id"] == 3001
    assert sent[1]["body"]["chat_id"] == 3002


def test_webhook_ignores_body_supplied_conversation_id(telegram_env):
    client, service, _sent, _delivery = telegram_env
    payload = _update(
        update_id=40,
        chat_id=4001,
        text="Hello",
        conversation_id="attacker-conversation",
    )

    response = _post(client, payload, **{HEADER: SECRET})

    assert response.status_code == 200
    assert service.calls == [
        (
            telegram_conversation_id(4001, secret=BOT_TOKEN),
            "Hello",
        )
    ]


def test_webhook_acknowledges_unsupported_update_without_processing(
    telegram_env,
):
    client, service, sent, _delivery = telegram_env

    response = _post(
        client,
        {"update_id": 50, "edited_message": {"text": "Edited"}},
        **{HEADER: SECRET},
    )

    assert response.status_code == 200
    assert response.json() == {"ok": True, "duplicate": False}
    assert service.calls == []
    assert sent == []


def test_webhook_sends_graceful_reply_for_non_text_message(telegram_env):
    client, service, sent, _delivery = telegram_env

    response = _post(
        client,
        _update(update_id=51, chat_id=5001, text=None),
        **{HEADER: SECRET},
    )

    assert response.status_code == 200
    assert service.calls == []
    assert sent == [
        {
            "url": f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            "body": {
                "chat_id": 5001,
                "text": UNSUPPORTED_MESSAGE_REPLY,
            },
        }
    ]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "not-an-object",
        {},
        {"update_id": "not-an-int"},
        {"update_id": True},
    ],
)
def test_webhook_rejects_malformed_updates(telegram_env, payload):
    client, service, sent, _delivery = telegram_env

    response = _post(client, payload, **{HEADER: SECRET})

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid Telegram update."}
    assert service.calls == []
    assert sent == []


def test_webhook_rejects_invalid_json(telegram_env):
    client, service, sent, _delivery = telegram_env

    response = client.post(
        "/api/telegram/webhook",
        content=b"{not-json",
        headers={
            HEADER: SECRET,
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid Telegram update."}
    assert service.calls == []
    assert sent == []


def test_webhook_missing_webhook_secret_returns_safe_503(
    telegram_env,
    monkeypatch,
):
    client, service, sent, _delivery = telegram_env
    monkeypatch.delenv("TELEGRAM_WEBHOOK_SECRET", raising=False)

    response = _post(client, _update(update_id=60), **{HEADER: SECRET})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Telegram service is temporarily unavailable."
    }
    assert service.calls == []
    assert sent == []


def test_webhook_missing_bot_token_returns_safe_503(
    telegram_env,
    monkeypatch,
):
    client, service, sent, _delivery = telegram_env
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)

    response = _post(client, _update(update_id=61), **{HEADER: SECRET})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Telegram service is temporarily unavailable."
    }
    assert service.calls == []
    assert sent == []


def test_webhook_stays_acknowledged_when_processing_fails(
    telegram_env,
    caplog,
):
    client, service, sent, _delivery = telegram_env
    secret = "database-password-value"
    service.error = RuntimeError(secret)
    caplog.set_level(logging.DEBUG)

    response = _post(
        client,
        _update(update_id=70, chat_id=7001, text="Hello"),
        **{HEADER: SECRET},
    )

    assert response.status_code == 200
    assert response.json() == {"ok": True, "duplicate": False}
    assert sent[0]["body"] == {
        "chat_id": 7001,
        "text": SERVICE_ERROR_REPLY,
    }
    assert secret not in response.text
    assert secret not in caplog.text


def test_webhook_stays_acknowledged_when_telegram_delivery_fails(
    telegram_env,
    caplog,
    monkeypatch,
):
    client, service, sent, delivery = telegram_env
    delivery["status"] = 500
    delivery["payload"] = {"ok": False}
    monkeypatch.setattr(
        logging.getLogger("app.channels.telegram"),
        "disabled",
        False,
    )
    caplog.set_level(logging.DEBUG)

    response = _post(
        client,
        _update(update_id=80, chat_id=8001, text="Hello"),
        **{HEADER: SECRET},
    )

    assert response.status_code == 200
    assert response.json() == {"ok": True, "duplicate": False}
    assert len(service.calls) == 1
    assert len(sent) == 1
    assert BOT_TOKEN not in caplog.text
    assert SECRET not in caplog.text
    assert "TelegramSendError" in caplog.text


def test_adapter_routes_through_chat_service_and_persists_isolated_conversations():
    connection = engine.connect()
    transaction = connection.begin()
    session_factory = sessionmaker(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )
    sent: list[tuple[int, str]] = []

    class _FakeBotAPI:
        def send_message(self, chat_id: int, text: str) -> None:
            sent.append((chat_id, text))

    try:
        fake_llm = FakeLLMClient(
            [
                LLMResponse(content="Reply for A", model="fake-model"),
                LLMResponse(content="Reply for B", model="fake-model"),
                LLMResponse(content="Second reply for A", model="fake-model"),
            ]
        )
        service = ChatService(
            client=fake_llm,
            session_factory=session_factory,
        )
        adapter = TelegramAdapter(
            service,
            _FakeBotAPI(),
            conversation_secret=BOT_TOKEN,
        )

        assert adapter.handle_update(
            _update(update_id=1, chat_id=9101, text="Hello from A")
        ) == "replied"
        assert adapter.handle_update(
            _update(update_id=2, chat_id=9202, text="Hello from B")
        ) == "replied"
        assert adapter.handle_update(
            _update(update_id=3, chat_id=9101, text="A follow-up")
        ) == "replied"

        conversation_a = telegram_conversation_id(9101, secret=BOT_TOKEN)
        conversation_b = telegram_conversation_id(9202, secret=BOT_TOKEN)
        assert conversation_a != conversation_b
        assert sent == [
            (9101, "Reply for A"),
            (9202, "Reply for B"),
            (9101, "Second reply for A"),
        ]
        assert len(fake_llm.requests) == 3

        with session_factory() as session:
            assert session.get(Conversation, conversation_a) is not None
            assert session.get(Conversation, conversation_b) is not None
            assert (
                session.scalar(
                    select(ConversationMessage.id).where(
                        ConversationMessage.conversation_id
                        == "attacker-conversation"
                    )
                )
                is None
            )
            messages_a = load_messages(session, conversation_a)
            messages_b = load_messages(session, conversation_b)

        assert [(m.role, m.content) for m in messages_a] == [
            ("user", "Hello from A"),
            ("assistant", "Reply for A"),
            ("user", "A follow-up"),
            ("assistant", "Second reply for A"),
        ]
        assert [(m.role, m.content) for m in messages_b] == [
            ("user", "Hello from B"),
            ("assistant", "Reply for B"),
        ]
    finally:
        transaction.rollback()
        connection.close()
