"""Signed browser sessions for the website chat."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import time
from dataclasses import dataclass

from app.chat_service import validate_conversation_id

CHAT_SESSION_COOKIE_NAME = "homely_session"
CHAT_SESSION_MAX_AGE_SECONDS = 60 * 60 * 24

_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


@dataclass(frozen=True, slots=True)
class BrowserSession:
    """A server-issued browser session bound to one conversation."""

    session_id: str
    conversation_id: str


def create_browser_session() -> BrowserSession:
    """Create an opaque browser session and server-generated conversation ID."""
    return BrowserSession(
        session_id=secrets.token_urlsafe(24),
        conversation_id=f"web-{secrets.token_urlsafe(24)}",
    )


def issue_session_cookie(
    session: BrowserSession,
    *,
    secret: str,
    now: float | None = None,
) -> str:
    """Serialize and sign a browser session for use in an HttpOnly cookie."""
    issued_at = time.time() if now is None else now
    payload = {
        "v": 1,
        "sid": session.session_id,
        "cid": session.conversation_id,
        "exp": int(issued_at) + CHAT_SESSION_MAX_AGE_SECONDS,
    }
    encoded_payload = _b64url_encode(
        json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )
    signature = _sign(encoded_payload, secret)
    return f"{encoded_payload}.{signature}"


def read_session_cookie(
    value: str | None,
    *,
    secret: str,
    now: float | None = None,
) -> BrowserSession | None:
    """Verify and decode a signed session cookie, or return None if invalid."""
    if not value or not isinstance(value, str):
        return None
    parts = value.split(".")
    if len(parts) != 2:
        return None
    encoded_payload, signature = parts
    if not encoded_payload or not signature:
        return None

    expected_signature = _sign(encoded_payload, secret)
    if not hmac.compare_digest(signature, expected_signature):
        return None

    try:
        payload_bytes = _b64url_decode(encoded_payload)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (
        binascii.Error,
        ValueError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ):
        return None

    if not isinstance(payload, dict) or payload.get("v") != 1:
        return None

    session_id = payload.get("sid")
    conversation_id = payload.get("cid")
    expires_at = payload.get("exp")
    if not isinstance(session_id, str) or not _SESSION_ID_PATTERN.fullmatch(
        session_id
    ):
        return None
    if not isinstance(conversation_id, str):
        return None
    try:
        normalized_conversation_id = validate_conversation_id(
            conversation_id
        )
    except ValueError:
        return None
    if isinstance(expires_at, bool) or not isinstance(expires_at, int):
        return None
    current_time = time.time() if now is None else now
    if expires_at <= int(current_time):
        return None

    return BrowserSession(
        session_id=session_id,
        conversation_id=normalized_conversation_id,
    )


def _sign(encoded_payload: str, secret: str) -> str:
    digest = hmac.new(
        secret.encode("utf-8"),
        encoded_payload.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return _b64url_encode(digest)


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)
