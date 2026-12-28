import os
import re
from pathlib import Path

from dotenv import load_dotenv

# Resolve from the repository root so the app behaves the same from any
# shell directory. Existing shell variables still take precedence.
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ENV_FILE)

DEFAULT_CHAT_RATE_LIMIT_PER_MINUTE = 20
MIN_CHAT_SESSION_SECRET_LENGTH = 32
MIN_TELEGRAM_WEBHOOK_SECRET_LENGTH = 32
MAX_TELEGRAM_WEBHOOK_SECRET_LENGTH = 256
_TELEGRAM_WEBHOOK_SECRET_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env and try again."
        )
    return url


def get_chat_session_secret() -> str:
    """Return the HMAC secret used to sign website chat session cookies."""
    secret = os.getenv("CHAT_SESSION_SECRET", "")
    if not secret:
        raise RuntimeError(
            "CHAT_SESSION_SECRET is not set. Configure it in the environment."
        )
    if len(secret) < MIN_CHAT_SESSION_SECRET_LENGTH:
        raise RuntimeError(
            "CHAT_SESSION_SECRET must be at least "
            f"{MIN_CHAT_SESSION_SECRET_LENGTH} characters."
        )
    return secret


def get_chat_rate_limit_per_minute() -> int:
    """Return the per-client chat request limit for a one-minute window."""
    raw = os.getenv("CHAT_RATE_LIMIT_PER_MINUTE", "").strip()
    if not raw:
        return DEFAULT_CHAT_RATE_LIMIT_PER_MINUTE
    try:
        limit = int(raw)
    except ValueError:
        return DEFAULT_CHAT_RATE_LIMIT_PER_MINUTE
    return max(1, limit)


def is_chat_cookie_secure() -> bool:
    """Require the Secure cookie attribute outside local development."""
    configured = os.getenv("CHAT_COOKIE_SECURE", "").strip().lower()
    if configured:
        return configured in {"1", "true", "yes", "on"}
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    return app_env not in {"development", "test", "local"}


def get_telegram_bot_token() -> str:
    """Return the Telegram Bot API token from environment configuration."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. Configure it in the environment."
        )
    return token


def get_telegram_webhook_secret() -> str:
    """Return and validate the Telegram webhook secret token."""
    secret = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
    if not secret:
        raise RuntimeError(
            "TELEGRAM_WEBHOOK_SECRET is not set. Configure it in the environment."
        )
    if not (
        MIN_TELEGRAM_WEBHOOK_SECRET_LENGTH
        <= len(secret)
        <= MAX_TELEGRAM_WEBHOOK_SECRET_LENGTH
    ):
        raise RuntimeError(
            "TELEGRAM_WEBHOOK_SECRET must be between "
            f"{MIN_TELEGRAM_WEBHOOK_SECRET_LENGTH} and "
            f"{MAX_TELEGRAM_WEBHOOK_SECRET_LENGTH} characters."
        )
    if not _TELEGRAM_WEBHOOK_SECRET_PATTERN.fullmatch(secret):
        raise RuntimeError(
            "TELEGRAM_WEBHOOK_SECRET may contain only letters, digits, "
            "underscores, and hyphens."
        )
    return secret
