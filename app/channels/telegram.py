"""Telegram channel adapter for Homely AI.

Incoming Telegram updates are translated into calls to the shared
``ChatService``; the adapter never calls the agent runtime directly.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any

from app.chat_service import ChatService

logger = logging.getLogger(__name__)

TELEGRAM_SECRET_TOKEN_HEADER = "X-Telegram-Bot-Api-Secret-Token"
DEFAULT_TELEGRAM_API_BASE_URL = "https://api.telegram.org"
DEFAULT_SEND_TIMEOUT_SECONDS = 10.0
DEFAULT_UPDATE_TTL_SECONDS = 60 * 60 * 24
DEFAULT_MAX_REMEMBERED_UPDATES = 4096

UNSUPPORTED_MESSAGE_REPLY = (
    "I can only read text messages right now. "
    "Please send your property question as text."
)
INVALID_MESSAGE_REPLY = (
    "That message could not be processed. Please shorten it to 4,000 "
    "characters or fewer and try again."
)
SERVICE_ERROR_REPLY = (
    "I’m having trouble completing that request right now. "
    "Please try again shortly."
)

_Clock = Callable[[], float]
_UrlOpener = Callable[..., Any]


def telegram_conversation_id(chat_id: int, *, secret: str) -> str:
    """Derive a stable server-controlled conversation ID for one Telegram chat.

    The raw Telegram chat ID is never used as the conversation identifier and
    is never accepted from message content.
    """
    if isinstance(chat_id, bool) or not isinstance(chat_id, int):
        raise ValueError("chat_id must be an integer")
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("secret must not be blank")
    digest = hmac.new(
        secret.encode("utf-8"),
        f"homely-telegram-chat:{chat_id}".encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"telegram-{digest[:48]}"


class TelegramUpdateDeduplicator:
    """Bounded in-process TTL store for idempotent webhook deliveries."""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_UPDATE_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_REMEMBERED_UPDATES,
        clock: _Clock | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock or time.monotonic
        self._entries: OrderedDict[int, float] = OrderedDict()
        self._lock = threading.Lock()

    def claim(self, update_id: int) -> bool:
        """Return True exactly once for an unseen, non-expired update ID."""
        if isinstance(update_id, bool) or not isinstance(update_id, int):
            raise ValueError("update_id must be an integer")
        now = self._clock()
        with self._lock:
            self._evict_expired(now)
            if update_id in self._entries:
                self._entries.move_to_end(update_id)
                return False
            if len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
            self._entries[update_id] = now + self._ttl_seconds
            return True

    def _evict_expired(self, now: float) -> None:
        expired = [
            update_id
            for update_id, expires_at in self._entries.items()
            if expires_at <= now
        ]
        for update_id in expired:
            del self._entries[update_id]


class TelegramSendError(RuntimeError):
    """Sanitized Telegram Bot API delivery failure."""


class TelegramBotAPI:
    """Minimal Telegram Bot API sender for ``sendMessage``."""

    def __init__(
        self,
        token: str,
        *,
        timeout_seconds: float = DEFAULT_SEND_TIMEOUT_SECONDS,
        opener: _UrlOpener | None = None,
        api_base_url: str = DEFAULT_TELEGRAM_API_BASE_URL,
    ) -> None:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Telegram bot token must not be blank")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._token = token.strip()
        self._timeout_seconds = timeout_seconds
        self._opener = opener or urllib.request.urlopen
        self._api_base_url = api_base_url.rstrip("/")

    def send_message(self, chat_id: int, text: str) -> None:
        """Send a text message or raise a sanitized ``TelegramSendError``.

        The standard-library HTTP client is used deliberately so bot-token URLs
        are not written to third-party HTTP client logs.
        """
        url = f"{self._api_base_url}/bot{self._token}/sendMessage"
        body = json.dumps(
            {"chat_id": chat_id, "text": text},
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json; charset=utf-8",
            },
            method="POST",
        )
        try:
            with self._opener(
                request,
                timeout=self._timeout_seconds,
            ) as response:
                status = getattr(response, "status", None)
                raw_response = response.read()
        except urllib.error.HTTPError as exc:
            raise TelegramSendError(
                f"Telegram API returned HTTP {exc.code}"
            ) from None
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            raise TelegramSendError(
                f"Telegram API request failed: {type(exc).__name__}"
            ) from None

        if isinstance(status, int) and not 200 <= status < 300:
            raise TelegramSendError(
                f"Telegram API returned HTTP {status}"
            )
        try:
            payload = json.loads(raw_response)
        except (ValueError, UnicodeDecodeError):
            raise TelegramSendError(
                "Telegram API returned invalid JSON"
            ) from None
        if not isinstance(payload, dict) or payload.get("ok") is not True:
            raise TelegramSendError("Telegram API rejected the message")


class TelegramAdapter:
    """Translate incoming Telegram updates into shared chat-service turns."""

    def __init__(
        self,
        chat_service: ChatService,
        bot_api: TelegramBotAPI,
        *,
        conversation_secret: str,
    ) -> None:
        if not isinstance(conversation_secret, str) or not conversation_secret:
            raise ValueError("conversation_secret must not be blank")
        self._chat_service = chat_service
        self._bot_api = bot_api
        self._conversation_secret = conversation_secret

    def conversation_id_for_chat(self, chat_id: int) -> str:
        return telegram_conversation_id(
            chat_id,
            secret=self._conversation_secret,
        )

    def handle_update(self, update: Mapping[str, Any]) -> str:
        """Process one verified update without raising to the webhook caller."""
        try:
            return self._handle_update(update)
        except Exception as exc:
            logger.error(
                "Telegram update processing failed safely: %s",
                type(exc).__name__,
            )
            return "failed"

    def _handle_update(self, update: Mapping[str, Any]) -> str:
        if not isinstance(update, Mapping):
            return "ignored"
        message = update.get("message")
        if not isinstance(message, Mapping):
            # Edited messages, callback queries, channel posts, etc.
            return "ignored"

        sender = message.get("from")
        if isinstance(sender, Mapping) and sender.get("is_bot") is True:
            return "ignored"

        chat = message.get("chat")
        if not isinstance(chat, Mapping):
            return "ignored"
        chat_id = chat.get("id")
        if isinstance(chat_id, bool) or not isinstance(chat_id, int):
            return "ignored"

        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            self._safe_send(chat_id, UNSUPPORTED_MESSAGE_REPLY)
            return "unsupported"

        conversation_id = self.conversation_id_for_chat(chat_id)
        try:
            response = self._chat_service.handle_message(
                conversation_id,
                text,
            )
        except ValueError:
            self._safe_send(chat_id, INVALID_MESSAGE_REPLY)
            return "invalid"
        except Exception as exc:
            logger.error(
                "Telegram chat processing failed safely: %s",
                type(exc).__name__,
            )
            self._safe_send(chat_id, SERVICE_ERROR_REPLY)
            return "failed"

        if response.conversation_id != conversation_id:
            logger.error("Chat service returned a mismatched conversation_id")
            self._safe_send(chat_id, SERVICE_ERROR_REPLY)
            return "failed"

        if response.outcome != "completed":
            logger.warning(
                "Telegram chat turn completed with outcome=%s",
                response.outcome,
            )
        self._safe_send(chat_id, response.reply)
        return "replied"

    def _safe_send(self, chat_id: int, text: str) -> bool:
        try:
            self._bot_api.send_message(chat_id, text)
            return True
        except Exception as exc:
            logger.error(
                "Telegram message delivery failed safely: %s",
                type(exc).__name__,
            )
            return False
