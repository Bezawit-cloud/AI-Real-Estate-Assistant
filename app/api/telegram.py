"""Telegram webhook endpoint for Homely AI."""

from __future__ import annotations

import hmac
import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from app.channels.telegram import (
    TELEGRAM_SECRET_TOKEN_HEADER,
    TelegramAdapter,
    TelegramBotAPI,
    TelegramUpdateDeduplicator,
)
from app.chat_service import ChatService, get_chat_service
from app.config import get_telegram_bot_token, get_telegram_webhook_secret

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/telegram", tags=["telegram"])

_SAFE_UNAVAILABLE_DETAIL = "Telegram service is temporarily unavailable."
_SAFE_UNAUTHORIZED_DETAIL = "Invalid webhook request."
_SAFE_INVALID_UPDATE_DETAIL = "Invalid Telegram update."

_update_deduplicator = TelegramUpdateDeduplicator()


class TelegramWebhookResponse(BaseModel):
    """Small acknowledgement returned to Telegram."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    duplicate: bool


def get_telegram_deduplicator() -> TelegramUpdateDeduplicator:
    return _update_deduplicator


def _load_bot_token() -> str:
    try:
        return get_telegram_bot_token()
    except RuntimeError as exc:
        logger.error(
            "Telegram bot configuration unavailable: %s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_SAFE_UNAVAILABLE_DETAIL,
        ) from None


def get_telegram_bot_api() -> TelegramBotAPI:
    return TelegramBotAPI(_load_bot_token())


def get_telegram_adapter(
    service: Annotated[ChatService, Depends(get_chat_service)],
    bot_api: Annotated[TelegramBotAPI, Depends(get_telegram_bot_api)],
) -> TelegramAdapter:
    return TelegramAdapter(
        service,
        bot_api,
        conversation_secret=_load_bot_token(),
    )


@router.post("/webhook", response_model=TelegramWebhookResponse)
async def telegram_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    adapter: Annotated[TelegramAdapter, Depends(get_telegram_adapter)],
    deduplicator: Annotated[
        TelegramUpdateDeduplicator,
        Depends(get_telegram_deduplicator),
    ],
) -> TelegramWebhookResponse:
    """Verify, acknowledge quickly, and process Telegram updates in background."""
    try:
        webhook_secret = get_telegram_webhook_secret()
    except RuntimeError as exc:
        logger.error(
            "Telegram webhook configuration unavailable: %s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_SAFE_UNAVAILABLE_DETAIL,
        ) from None

    provided_secret = request.headers.get(TELEGRAM_SECRET_TOKEN_HEADER)
    if provided_secret is None or not hmac.compare_digest(
        provided_secret.encode("utf-8"),
        webhook_secret.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=_SAFE_UNAUTHORIZED_DETAIL,
        )

    try:
        payload: Any = json.loads(await request.body())
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_SAFE_INVALID_UPDATE_DETAIL,
        ) from None

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_SAFE_INVALID_UPDATE_DETAIL,
        )

    update_id = payload.get("update_id")
    if isinstance(update_id, bool) or not isinstance(update_id, int):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_SAFE_INVALID_UPDATE_DETAIL,
        )

    if not deduplicator.claim(update_id):
        return TelegramWebhookResponse(ok=True, duplicate=True)

    background_tasks.add_task(adapter.handle_update, payload)
    return TelegramWebhookResponse(ok=True, duplicate=False)
