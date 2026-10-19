import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve from the repository root so the app behaves the same from any
# shell directory. Existing shell variables still take precedence.
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(ENV_FILE)


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env and try again."
        )
    return url
