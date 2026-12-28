"""Focused unit tests for the Telegram channel adapter."""

from __future__ import annotations

import json
import logging
import urllib.error

import pytest

from app.channels.telegram import (
    INVALID_MESSAGE_REPLY,
    SERVICE_ERROR_REPLY,
    UNSUPPORTED_MESSAGE_REPLY,
    TelegramAdapter,
    TelegramBotAPI,
    TelegramSendError,
    TelegramUpdateDeduplicator,
    telegram_conversation_id,
)
from app.chat_service import (
    ChatResponse,
    validate_conversation_id,
)
from app.config import (
    get_telegram_bot_token,
    get_telegram_webhook_secret,
)

BOT_TOKEN = "123456:TEST-telegram-bot-token"
WEBHOOK_SECRET = "w" * 48


class _RecordingChatService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.reply = "Hello from Homely AI."
        self.outcome = "completed"
        self.error: Exception | None = None
        self.return_conversation_id: str | None = None

    def handle_message(
        self,
        conversation_id: str,
        user_message: str,
    ) -> ChatResponse:
        self.calls.append((conversation_id, user_message))
        if self.error is not None:
            raise self.error
        return ChatResponse(
            conversation_id=self.return_conversation_id or conversation_id,
            reply=self.reply,
            outcome=self.outcome,
        )


class _RecordingBotAPI:
    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []
        self.error: Exception | None = None

    def send_message(self, chat_id: int, text: str) -> None:
        if self.error is not None:
            raise self.error
        self.sent.append((chat_id, text))


class _FakeHTTPResponse:
    def __init__(self, status: int, payload) -> None:
        self.status = status
        if isinstance(payload, bytes):
            self._raw = payload
        else:
            self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self) -> bytes:
        return self._raw


def _message_update(
    *,
    update_id: int = 1,
    chat_id: int = 987654321,
    text: str | None = "Hello",
    **message_extra,
) -> dict:
    message = {
        "message_id": 42,
        "from": {"id": chat_id, "is_bot": False},
        "chat": {"id": chat_id, "type": "private"},
        "date": 1_700_000_000,
        **message_extra,
    }
    if text is not None:
        message["text"] = text
    return {"update_id": update_id, "message": message}


@pytest.fixture()
def adapter_env():
    service = _RecordingChatService()
    bot_api = _RecordingBotAPI()
    adapter = TelegramAdapter(
        service,
        bot_api,
        conversation_secret=BOT_TOKEN,
    )
    return adapter, service, bot_api


def test_telegram_config_requires_bot_token(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        get_telegram_bot_token()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "   ")
    with pytest.raises(RuntimeError):
        get_telegram_bot_token()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "  test-token  ")
    assert get_telegram_bot_token() == "test-token"


@pytest.mark.parametrize(
    "value",
    [
        "",
        "short",
        "x" * 31,
        "x" * 257,
        "has space " + "x" * 32,
        "bad/slash" + "x" * 32,
        "dot.value" + "x" * 32,
    ],
)
def test_telegram_webhook_secret_rejects_invalid_values(
    monkeypatch,
    value,
):
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", value)
    with pytest.raises(RuntimeError):
        get_telegram_webhook_secret()


def test_telegram_webhook_secret_accepts_telegram_allowed_characters(
    monkeypatch,
):
    secret = "Az09_-" * 6
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", f"  {secret}  ")

    assert get_telegram_webhook_secret() == secret


def test_conversation_id_is_stable_valid_and_server_derived():
    first = telegram_conversation_id(123456789, secret=BOT_TOKEN)
    second = telegram_conversation_id(123456789, secret=BOT_TOKEN)

    assert first == second
    assert validate_conversation_id(first) == first
    assert first.startswith("telegram-")
    assert "123456789" not in first


def test_conversation_ids_are_isolated_by_chat_and_secret():
    chat_a = telegram_conversation_id(101, secret=BOT_TOKEN)
    chat_b = telegram_conversation_id(102, secret=BOT_TOKEN)
    other_secret = telegram_conversation_id(101, secret="other-secret")

    assert chat_a != chat_b
    assert chat_a != other_secret


@pytest.mark.parametrize("chat_id", [True, False, "101", 101.0, None])
def test_conversation_id_rejects_non_integer_chat_ids(chat_id):
    with pytest.raises(ValueError):
        telegram_conversation_id(chat_id, secret=BOT_TOKEN)


@pytest.mark.parametrize("secret", ["", "   "])
def test_conversation_id_rejects_blank_secret(secret):
    with pytest.raises(ValueError):
        telegram_conversation_id(101, secret=secret)


def test_deduplicator_claims_each_update_id_once():
    deduplicator = TelegramUpdateDeduplicator()

    assert deduplicator.claim(10) is True
    assert deduplicator.claim(10) is False
    assert deduplicator.claim(11) is True


def test_deduplicator_expires_entries_after_ttl():
    now = [100.0]
    deduplicator = TelegramUpdateDeduplicator(
        ttl_seconds=60,
        clock=lambda: now[0],
    )

    assert deduplicator.claim(1) is True
    now[0] = 159.9
    assert deduplicator.claim(1) is False
    now[0] = 160.0
    assert deduplicator.claim(1) is True


def test_deduplicator_evicts_oldest_entry_at_capacity():
    deduplicator = TelegramUpdateDeduplicator(max_entries=2)

    assert deduplicator.claim(1) is True
    assert deduplicator.claim(2) is True
    assert deduplicator.claim(3) is True
    assert deduplicator.claim(2) is False
    assert deduplicator.claim(3) is False
    assert deduplicator.claim(1) is True


def test_telegram_bot_api_sends_expected_payload_and_url():
    captured: list[tuple[object, float]] = []

    def opener(request, *, timeout):
        captured.append((request, timeout))
        return _FakeHTTPResponse(200, {"ok": True, "result": {}})

    api = TelegramBotAPI(
        BOT_TOKEN,
        timeout_seconds=7.5,
        opener=opener,
    )

    api.send_message(4242, "Hello customer")

    assert len(captured) == 1
    request, timeout = captured[0]
    assert request.get_method() == "POST"
    assert request.full_url == (
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    )
    assert request.get_header("Content-type") == (
        "application/json; charset=utf-8"
    )
    assert json.loads(request.data) == {
        "chat_id": 4242,
        "text": "Hello customer",
    }
    assert timeout == 7.5


@pytest.mark.parametrize(
    ("status_code", "payload"),
    [
        (500, {"ok": False}),
        (401, {"ok": False}),
        (200, {"ok": False, "description": "Bad Request"}),
        (200, ["not", "an", "object"]),
    ],
)
def test_telegram_bot_api_raises_sanitized_error_for_api_failures(
    status_code,
    payload,
):
    def opener(request, *, timeout):
        return _FakeHTTPResponse(status_code, payload)

    api = TelegramBotAPI(BOT_TOKEN, opener=opener)

    with pytest.raises(TelegramSendError) as exc_info:
        api.send_message(4242, "Hello")

    assert BOT_TOKEN not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_telegram_bot_api_sanitizes_http_error_response():
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    def opener(request, *, timeout):
        raise urllib.error.HTTPError(url, 500, "server error", None, None)

    api = TelegramBotAPI(BOT_TOKEN, opener=opener)

    with pytest.raises(TelegramSendError) as exc_info:
        api.send_message(4242, "Hello")

    assert str(exc_info.value) == "Telegram API returned HTTP 500"
    assert BOT_TOKEN not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_telegram_bot_api_rejects_invalid_json_response():
    def opener(request, *, timeout):
        return _FakeHTTPResponse(200, b"not-json")

    api = TelegramBotAPI(BOT_TOKEN, opener=opener)

    with pytest.raises(TelegramSendError, match="invalid JSON"):
        api.send_message(4242, "Hello")


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("timeout at secret url"),
        TimeoutError("timeout at secret url"),
        OSError("timeout at secret url"),
    ],
)
def test_telegram_bot_api_sanitizes_transport_errors(error):
    def opener(request, *, timeout):
        raise error

    api = TelegramBotAPI(BOT_TOKEN, opener=opener)

    with pytest.raises(TelegramSendError) as exc_info:
        api.send_message(4242, "Hello")

    assert "Telegram API request failed" in str(exc_info.value)
    assert BOT_TOKEN not in str(exc_info.value)
    assert "secret url" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_telegram_bot_api_rejects_blank_token():
    with pytest.raises(ValueError):
        TelegramBotAPI("   ")


def test_adapter_routes_text_message_through_chat_service(adapter_env):
    adapter, service, bot_api = adapter_env
    update = _message_update(chat_id=777, text="Find a two-bedroom in Bole")

    status = adapter.handle_update(update)

    expected_conversation_id = telegram_conversation_id(
        777,
        secret=BOT_TOKEN,
    )
    assert status == "replied"
    assert service.calls == [
        (expected_conversation_id, "Find a two-bedroom in Bole")
    ]
    assert bot_api.sent == [(777, "Hello from Homely AI.")]


def test_adapter_isolates_conversations_by_telegram_chat(adapter_env):
    adapter, service, bot_api = adapter_env

    adapter.handle_update(_message_update(chat_id=111, text="From A"))
    adapter.handle_update(_message_update(chat_id=222, text="From B"))
    adapter.handle_update(_message_update(chat_id=111, text="A again"))

    conversation_a = telegram_conversation_id(111, secret=BOT_TOKEN)
    conversation_b = telegram_conversation_id(222, secret=BOT_TOKEN)
    assert conversation_a != conversation_b
    assert service.calls == [
        (conversation_a, "From A"),
        (conversation_b, "From B"),
        (conversation_a, "A again"),
    ]


def test_adapter_ignores_user_supplied_conversation_ids(adapter_env):
    adapter, service, _bot_api = adapter_env
    update = _message_update(
        chat_id=333,
        text="Hello",
        conversation_id="attacker-controlled-conversation",
    )
    update["conversation_id"] = "attacker-top-level"

    adapter.handle_update(update)

    assert service.calls == [
        (
            telegram_conversation_id(333, secret=BOT_TOKEN),
            "Hello",
        )
    ]


@pytest.mark.parametrize(
    "update",
    [
        {"update_id": 1, "edited_message": {"text": "edited"}},
        {"update_id": 2, "callback_query": {"id": "callback"}},
        {"update_id": 3, "channel_post": {"text": "post"}},
        {"update_id": 4},
        {"update_id": 5, "message": "not-a-mapping"},
        {
            "update_id": 6,
            "message": {"text": "missing chat"},
        },
        {
            "update_id": 7,
            "message": {"chat": {"id": "not-an-int"}, "text": "Hello"},
        },
        {
            "update_id": 8,
            "message": {
                "chat": {"id": 555},
                "text": "Hello",
                "from": {"id": 555, "is_bot": True},
            },
        },
    ],
)
def test_adapter_acknowledges_and_ignores_unsupported_updates(
    adapter_env,
    update,
):
    adapter, service, bot_api = adapter_env

    status = adapter.handle_update(update)

    assert status == "ignored"
    assert service.calls == []
    assert bot_api.sent == []


@pytest.mark.parametrize("text", [None, "", "   \n\t", 123])
def test_adapter_replies_gracefully_to_non_text_messages(
    adapter_env,
    text,
):
    adapter, service, bot_api = adapter_env
    update = _message_update(chat_id=444, text=text)

    status = adapter.handle_update(update)

    assert status == "unsupported"
    assert service.calls == []
    assert bot_api.sent == [(444, UNSUPPORTED_MESSAGE_REPLY)]


def test_adapter_handles_chat_service_validation_errors_safely(
    adapter_env,
):
    adapter, service, bot_api = adapter_env
    service.error = ValueError("user_message is too long")

    status = adapter.handle_update(_message_update(chat_id=445, text="x"))

    assert status == "invalid"
    assert service.calls
    assert bot_api.sent == [(445, INVALID_MESSAGE_REPLY)]


def test_adapter_handles_chat_service_exceptions_without_leaking_details(
    adapter_env,
    caplog,
    monkeypatch,
):
    adapter, service, bot_api = adapter_env
    secret = "database-password-value"
    service.error = RuntimeError(secret)
    monkeypatch.setattr(
        logging.getLogger("app.channels.telegram"),
        "disabled",
        False,
    )
    caplog.set_level(logging.DEBUG)

    status = adapter.handle_update(_message_update(chat_id=446, text="Hello"))

    assert status == "failed"
    assert bot_api.sent == [(446, SERVICE_ERROR_REPLY)]
    assert secret not in caplog.text
    assert "RuntimeError" in caplog.text


def test_adapter_rejects_mismatched_service_conversation_id(adapter_env):
    adapter, service, bot_api = adapter_env
    service.return_conversation_id = "telegram-another-conversation"

    status = adapter.handle_update(_message_update(chat_id=447, text="Hello"))

    assert status == "failed"
    assert bot_api.sent == [(447, SERVICE_ERROR_REPLY)]


def test_adapter_passes_safe_service_outcome_reply_through(adapter_env):
    adapter, service, bot_api = adapter_env
    service.reply = "The property service is unavailable right now."
    service.outcome = "provider_error"

    status = adapter.handle_update(_message_update(chat_id=448, text="Hello"))

    assert status == "replied"
    assert bot_api.sent == [
        (448, "The property service is unavailable right now.")
    ]


def test_adapter_handles_telegram_delivery_errors_safely(
    adapter_env,
    caplog,
    monkeypatch,
):
    adapter, _service, bot_api = adapter_env
    bot_api.error = TelegramSendError("Telegram API returned HTTP 500")
    monkeypatch.setattr(
        logging.getLogger("app.channels.telegram"),
        "disabled",
        False,
    )
    caplog.set_level(logging.DEBUG)

    status = adapter.handle_update(_message_update(chat_id=449, text="Hello"))

    assert status == "replied"
    assert BOT_TOKEN not in caplog.text
    assert "TelegramSendError" in caplog.text


def test_adapter_swallows_unexpected_parsing_errors():
    adapter = TelegramAdapter(
        _RecordingChatService(),
        _RecordingBotAPI(),
        conversation_secret=BOT_TOKEN,
    )

    assert adapter.handle_update(object()) == "ignored"
