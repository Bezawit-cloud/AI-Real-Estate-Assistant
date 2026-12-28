"""Unit tests for signed website chat browser sessions."""

from __future__ import annotations

import base64
import json

import pytest

from app.chat_service import validate_conversation_id
from app.web_sessions import (
    CHAT_SESSION_MAX_AGE_SECONDS,
    BrowserSession,
    create_browser_session,
    issue_session_cookie,
    read_session_cookie,
)

SECRET = "s" * 48
OTHER_SECRET = "o" * 48


def _b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def test_issue_and_read_session_cookie_round_trip():
    session = BrowserSession(
        session_id="session_1234567890abcdef",
        conversation_id="web-conversation-123",
    )

    token = issue_session_cookie(session, secret=SECRET, now=1000)

    assert token.count(".") == 1
    assert (
        read_session_cookie(token, secret=SECRET, now=1001) == session
    )


def test_create_browser_session_generates_unique_server_ids():
    first = create_browser_session()
    second = create_browser_session()

    assert first != second
    assert first.session_id != second.session_id
    assert first.conversation_id != second.conversation_id
    assert first.conversation_id.startswith("web-")
    assert validate_conversation_id(first.conversation_id) == (
        first.conversation_id
    )


def test_tampered_payload_is_rejected():
    session = create_browser_session()
    token = issue_session_cookie(session, secret=SECRET, now=1000)
    encoded_payload, signature = token.split(".")
    payload = json.loads(
        base64.urlsafe_b64decode(
            encoded_payload + "=" * (-len(encoded_payload) % 4)
        )
    )
    payload["cid"] = "web-victim-conversation"
    forged_payload = _b64url(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    forged_token = f"{forged_payload}.{signature}"

    assert (
        read_session_cookie(forged_token, secret=SECRET, now=1001) is None
    )


def test_tampered_signature_is_rejected():
    session = create_browser_session()
    token = issue_session_cookie(session, secret=SECRET, now=1000)
    replacement = "A" if token[-1] != "A" else "B"
    tampered = token[:-1] + replacement

    assert read_session_cookie(tampered, secret=SECRET, now=1001) is None


def test_cookie_signed_with_another_secret_is_rejected():
    session = create_browser_session()
    token = issue_session_cookie(session, secret=OTHER_SECRET, now=1000)

    assert read_session_cookie(token, secret=SECRET, now=1001) is None


def test_expired_cookie_is_rejected():
    session = create_browser_session()
    token = issue_session_cookie(session, secret=SECRET, now=1000)
    expires_at = 1000 + CHAT_SESSION_MAX_AGE_SECONDS

    assert (
        read_session_cookie(token, secret=SECRET, now=expires_at - 1)
        == session
    )
    assert read_session_cookie(token, secret=SECRET, now=expires_at) is None


@pytest.mark.parametrize(
    "token",
    [
        None,
        "",
        "not-a-token",
        "one.two.three",
        ".signature",
        "payload.",
        "!!!.???",
    ],
)
def test_malformed_cookies_are_rejected(token):
    assert read_session_cookie(token, secret=SECRET, now=1000) is None
