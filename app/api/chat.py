"""Website chat API for Homely AI."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.chat_service import (
    MAX_MESSAGE_LENGTH,
    ChatService,
    get_chat_service,
)
from app.config import (
    get_chat_rate_limit_per_minute,
    get_chat_session_secret,
    is_chat_cookie_secure,
)
from app.web_sessions import (
    CHAT_SESSION_COOKIE_NAME,
    CHAT_SESSION_MAX_AGE_SECONDS,
    create_browser_session,
    issue_session_cookie,
    read_session_cookie,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

_CHAT_RATE_LIMIT_WINDOW_SECONDS = 60.0
_SAFE_UNAVAILABLE_DETAIL = "Chat service is temporarily unavailable."
_SAFE_RATE_LIMIT_DETAIL = "Too many chat requests. Please try again later."


class ChatMessageRequest(BaseModel):
    """Customer message accepted by the website chat endpoint."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class ChatMessageResponse(BaseModel):
    """Customer-safe chat response fields."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    reply: str
    outcome: str


class SlidingWindowRateLimiter:
    """Small in-process per-key sliding-window rate limiter."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        max_tracked_keys: int = 1024,
    ) -> None:
        self._clock = clock or time.monotonic
        self._max_tracked_keys = max_tracked_keys
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: float = _CHAT_RATE_LIMIT_WINDOW_SECONDS,
    ) -> int | None:
        """Record a request or return seconds until the caller may retry."""
        now = self._clock()
        cutoff = now - window_seconds
        with self._lock:
            if len(self._hits) >= self._max_tracked_keys:
                stale_keys = [
                    candidate
                    for candidate, hits in self._hits.items()
                    if not hits or hits[-1] <= cutoff
                ]
                for stale_key in stale_keys:
                    del self._hits[stale_key]

            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(
                    1,
                    math.ceil(window_seconds - (now - hits[0])),
                )
                return retry_after
            hits.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_rate_limiter = SlidingWindowRateLimiter()

ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]


@router.post("/message", response_model=ChatMessageResponse)
def send_chat_message(
    payload: ChatMessageRequest,
    request: Request,
    response: Response,
    service: ChatServiceDep,
) -> ChatMessageResponse:
    """Run one website chat turn bound to a signed browser session."""
    client_key = request.client.host if request.client is not None else "unknown"
    retry_after = _rate_limiter.check(
        client_key,
        limit=get_chat_rate_limit_per_minute(),
    )
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=_SAFE_RATE_LIMIT_DETAIL,
            headers={"Retry-After": str(retry_after)},
        )

    try:
        session_secret = get_chat_session_secret()
    except RuntimeError as exc:
        logger.error(
            "Chat session configuration unavailable: %s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_SAFE_UNAVAILABLE_DETAIL,
        ) from None

    session = read_session_cookie(
        request.cookies.get(CHAT_SESSION_COOKIE_NAME),
        secret=session_secret,
    )
    if session is None:
        session = create_browser_session()

    try:
        result = service.handle_message(
            session.conversation_id,
            payload.message,
        )
    except Exception as exc:
        logger.error("Chat endpoint failed safely: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_SAFE_UNAVAILABLE_DETAIL,
        ) from None

    if result.conversation_id != session.conversation_id:
        logger.error("Chat service returned a mismatched conversation_id")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_SAFE_UNAVAILABLE_DETAIL,
        )

    response.set_cookie(
        key=CHAT_SESSION_COOKIE_NAME,
        value=issue_session_cookie(session, secret=session_secret),
        max_age=CHAT_SESSION_MAX_AGE_SECONDS,
        path="/api/chat",
        secure=is_chat_cookie_secure(),
        httponly=True,
        samesite="lax",
    )
    response.headers["Cache-Control"] = "no-store"

    return ChatMessageResponse(
        conversation_id=session.conversation_id,
        reply=result.reply,
        outcome=result.outcome,
    )
