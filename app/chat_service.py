"""Shared, channel-independent service for customer chat turns."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass

from app.agent.runtime import AgentResult, SessionFactory, run_agent
from app.llm.client import LLMClient
from app.llm.gemini import GeminiLLMClient

logger = logging.getLogger(__name__)

MAX_CONVERSATION_ID_LENGTH = 128
MAX_MESSAGE_LENGTH = 4000

_PROVIDER_ERROR_REPLY = (
    "I’m having trouble reaching the property service right now. "
    "Please try again shortly."
)
_SERVICE_ERROR_REPLY = (
    "I’m having trouble completing that request right now. "
    "Please try again shortly."
)
_CONVERSATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")

ClientFactory = Callable[[], LLMClient]


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """Customer-safe result of one chat turn."""

    conversation_id: str
    reply: str
    outcome: str


def validate_conversation_id(conversation_id: str) -> str:
    """Validate and normalize a server-issued conversation identifier."""
    if not isinstance(conversation_id, str):
        raise ValueError("conversation_id must be a string")
    normalized = conversation_id.strip()
    if not normalized:
        raise ValueError("conversation_id must not be blank")
    if len(normalized) > MAX_CONVERSATION_ID_LENGTH:
        raise ValueError("conversation_id is too long")
    if not _CONVERSATION_ID_PATTERN.fullmatch(normalized):
        raise ValueError("conversation_id contains invalid characters")
    return normalized


def validate_user_message(user_message: str) -> str:
    """Validate a customer message without altering its content."""
    if not isinstance(user_message, str):
        raise ValueError("user_message must be a string")
    if not user_message.strip():
        raise ValueError("user_message must not be blank")
    if len(user_message) > MAX_MESSAGE_LENGTH:
        raise ValueError("user_message is too long")
    return user_message


def _create_gemini_client() -> LLMClient:
    return GeminiLLMClient()


class ChatService:
    """Share one LLM client and delegate chat turns to the existing runtime."""

    def __init__(
        self,
        *,
        client: LLMClient | None = None,
        client_factory: ClientFactory | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        if client is not None and client_factory is not None:
            raise ValueError("provide either client or client_factory, not both")
        self._client = client
        self._client_factory = client_factory or _create_gemini_client
        self._session_factory = session_factory
        self._client_lock = threading.Lock()

    def handle_message(
        self,
        conversation_id: str,
        user_message: str,
    ) -> ChatResponse:
        """Run one agent turn and return only customer-safe response fields."""
        safe_conversation_id = validate_conversation_id(conversation_id)
        safe_user_message = validate_user_message(user_message)

        try:
            client = self._get_client()
        except Exception as exc:
            logger.warning(
                "Chat provider client unavailable: %s",
                type(exc).__name__,
            )
            return ChatResponse(
                conversation_id=safe_conversation_id,
                reply=_PROVIDER_ERROR_REPLY,
                outcome="provider_error",
            )

        try:
            result = run_agent(
                safe_conversation_id,
                safe_user_message,
                client=client,
                session_factory=self._session_factory,
            )
        except Exception as exc:
            logger.error(
                "Chat service failed safely: %s",
                type(exc).__name__,
            )
            return ChatResponse(
                conversation_id=safe_conversation_id,
                reply=_SERVICE_ERROR_REPLY,
                outcome="service_error",
            )

        return _safe_response(result)

    def _get_client(self) -> LLMClient:
        if self._client is not None:
            return self._client

        with self._client_lock:
            if self._client is None:
                self._client = self._client_factory()
        return self._client


def _safe_response(result: AgentResult) -> ChatResponse:
    return ChatResponse(
        conversation_id=result.conversation_id,
        reply=result.reply,
        outcome=result.outcome,
    )


_default_service: ChatService | None = None
_default_service_lock = threading.Lock()


def get_chat_service() -> ChatService:
    """Return the process-wide shared chat service."""
    global _default_service
    if _default_service is None:
        with _default_service_lock:
            if _default_service is None:
                _default_service = ChatService()
    return _default_service
