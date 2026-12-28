"""Focused checks for the Vercel deployment configuration."""

from __future__ import annotations

import importlib
import json
import sys
import tomllib
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.agent.runtime import DEFAULT_MAX_ITERATIONS
from app.channels.telegram import DEFAULT_SEND_TIMEOUT_SECONDS
from app.llm.client import LLMRequest
from app.main import STATIC_DIR, app

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_pyproject() -> dict:
    return tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())


def _non_comment_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_vercel_json_configures_fastapi_function_duration_and_exclusions():
    config = json.loads((PROJECT_ROOT / "vercel.json").read_text())

    assert config["$schema"] == "https://openapi.vercel.sh/vercel.json"
    assert config["framework"] == "fastapi"

    function = config["functions"]["app/main.py"]
    max_duration = function["maxDuration"]
    assert isinstance(max_duration, int)
    assert max_duration <= 300  # Vercel Hobby maximum for Python functions
    default_llm_timeout = LLMRequest.model_fields["timeout_seconds"].default
    worst_case_turn = (
        DEFAULT_MAX_ITERATIONS * default_llm_timeout
        + DEFAULT_SEND_TIMEOUT_SECONDS
    )
    assert max_duration >= worst_case_turn

    excluded = function["excludeFiles"]
    for pattern in ["tests/**", "eval/**", "docs/**", "scripts/**", ".env", ".env.*"]:
        assert pattern in excluded
    assert "app/static" not in excluded
    assert "app/**" not in excluded


def test_vercel_entrypoint_resolves_to_top_level_fastapi_app():
    config = _read_pyproject()
    entrypoint = config["tool"]["vercel"]["entrypoint"]

    module_name, attribute_name = entrypoint.split(":")
    assert module_name == "app.main"
    assert attribute_name == "app"

    module = importlib.import_module(module_name)
    assert isinstance(getattr(module, attribute_name), FastAPI)
    assert getattr(module, attribute_name) is app

    vercel_config = json.loads((PROJECT_ROOT / "vercel.json").read_text())
    expected_function_key = module_name.replace(".", "/") + ".py"
    assert expected_function_key in vercel_config["functions"]


def test_python_version_and_dependencies_are_vercel_compatible():
    config = _read_pyproject()
    assert config["project"]["requires-python"] == ">=3.12"

    pinned_python = (PROJECT_ROOT / ".python-version").read_text().strip()
    assert pinned_python == "3.12"
    assert pinned_python in {"3.12", "3.13", "3.14", "3.15"}
    assert sys.version_info >= (3, 12)

    lock_text = (PROJECT_ROOT / "uv.lock").read_text()
    assert 'requires-python = ">=3.12"' in lock_text
    lock = tomllib.loads(lock_text)
    locked_packages = {package["name"] for package in lock["package"]}

    runtime_dependencies = " ".join(config["project"]["dependencies"])
    for package in [
        "alembic",
        "fastapi",
        "google-genai",
        "psycopg",
        "python-dotenv",
        "sqlalchemy",
        "uvicorn",
    ]:
        assert package in runtime_dependencies
        assert package in locked_packages
    # google-genai 3.x imports httpx2 internally; ensure it remains locked.
    assert "httpx2" in locked_packages

    assert "pytest" not in runtime_dependencies.lower()
    assert "httpx>=" not in runtime_dependencies


def test_vercelignore_keeps_local_secrets_out_and_runtime_files_in():
    patterns = _non_comment_lines(PROJECT_ROOT / ".vercelignore")

    assert ".env" in patterns
    assert ".env.*" in patterns
    assert "!.env.example" in patterns
    assert "tests/" in patterns
    assert "scripts/" in patterns

    for runtime_pattern in [
        "app/",
        "app/static/",
        "app/**",
        "pyproject.toml",
        "uv.lock",
        "alembic.ini",
        ".python-version",
    ]:
        assert runtime_pattern not in patterns

    for relative_path in [
        "app/main.py",
        "app/static/index.html",
        "app/static/styles.css",
        "app/static/app.js",
        "app/static/assets/favicon.svg",
        "app/static/assets/photo-fallback.svg",
        "pyproject.toml",
        "uv.lock",
        "alembic.ini",
    ]:
        assert (PROJECT_ROOT / relative_path).is_file()


def test_vercel_entry_routes_and_static_assets_are_preserved():
    direct_paths = {getattr(route, "path", None) for route in app.routes}
    documented_paths = set(app.openapi()["paths"])

    assert {"/", "/static"} <= direct_paths
    assert {
        "/health",
        "/properties",
        "/properties/{property_id}",
        "/api/chat/message",
        "/api/telegram/webhook",
    } <= documented_paths

    static_mounts = [
        route
        for route in app.routes
        if getattr(route, "path", None) == "/static"
        and isinstance(getattr(route, "app", None), StaticFiles)
    ]
    assert len(static_mounts) == 1
    assert Path(static_mounts[0].app.directory) == STATIC_DIR

    for asset in [
        "index.html",
        "styles.css",
        "app.js",
        "assets/favicon.svg",
        "assets/homely-mark.svg",
        "assets/homely-mark-light.svg",
        "assets/photo-fallback.svg",
    ]:
        assert (STATIC_DIR / asset).is_file()


def test_deployment_documentation_covers_required_operational_topics():
    readme = (PROJECT_ROOT / "README.md").read_text()

    for heading in [
        "## Deploying to Vercel",
        "### Required Vercel environment variables",
        "### PostgreSQL connectivity",
        "### Local Vercel development",
        "### Preview deployment checklist",
        "### Vercel concurrency, state, and background-processing limits",
    ]:
        assert heading in readme

    for term in [
        "DATABASE_URL",
        "postgresql+psycopg://",
        "sslmode=require",
        "CHAT_SESSION_SECRET",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_WEBHOOK_SECRET",
        "vercel dev",
        "SlidingWindowRateLimiter",
        "TelegramUpdateDeduplicator",
        "BackgroundTasks",
        "does **not** prove live Gemini or Telegram success",
    ]:
        assert term in readme
