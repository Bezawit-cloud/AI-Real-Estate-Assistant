"""Google Gemini adapter for the provider-independent LLM client contract."""

import json
import os
from typing import Any

import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# Importing the project config loads the repository .env into os.environ,
# matching how the rest of the app reads configuration.
from app import config as _project_config  # noqa: F401
from app.llm.client import (
    LLMInvalidResponseError,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)

DEFAULT_MODEL = "gemini-3.8-flash"


def _sanitize_schema(value: Any) -> Any:
    """Remove Gemini-unsupported keywords and keep equivalent constraints."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, child in value.items():
            if key in {"default", "minLength"}:
                continue
            if key == "exclusiveMinimum":
                if value.get("type") == "integer" and isinstance(child, int):
                    sanitized.setdefault("minimum", child + 1)
                continue
            sanitized[key] = _sanitize_schema(child)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_schema(item) for item in value]
    return value


def _gemini_response_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Wrap the union in a root object and hoist reusable definitions."""
    sanitized = _sanitize_schema(schema)
    definitions = sanitized.pop("$defs", None)
    wrapped: dict[str, Any] = {
        "type": "object",
        "properties": {"result": sanitized},
        "required": ["result"],
        "additionalProperties": False,
    }
    if definitions is not None:
        wrapped["$defs"] = definitions
    return wrapped


def _build_contents(request: LLMRequest) -> list[types.Content]:
    contents = [
        types.Content(
            role="user" if message.role == "user" else "model",
            parts=[types.Part.from_text(text=message.content)],
        )
        for message in request.history
    ]
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=request.user_message)],
        )
    )
    return contents


def _build_config(request: LLMRequest) -> types.GenerateContentConfig:
    config: dict[str, Any] = {
        "system_instruction": request.system_prompt,
        "http_options": types.HttpOptions(
            timeout=max(1, int(request.timeout_seconds * 1000))
        ),
    }
    if request.response_schema is not None:
        config["response_mime_type"] = "application/json"
        config["response_json_schema"] = _gemini_response_schema(
            request.response_schema
        )
        # Extraction should be reproducible; creative sampling is not useful.
        config["temperature"] = 0.0
    return types.GenerateContentConfig(**config)


class GeminiLLMClient:
    """Gemini implementation of the existing ``LLMClient`` protocol."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._model = model or os.getenv("LLM_MODEL") or DEFAULT_MODEL

        if client is None:
            resolved_key = api_key or os.getenv("LLM_API_KEY")
            if not resolved_key:
                raise LLMProviderError("LLM_API_KEY is not set.")
            client = genai.Client(api_key=resolved_key)

        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        structured = request.response_schema is not None
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=_build_contents(request),
                config=_build_config(request),
            )
        except (httpx2.TimeoutException, TimeoutError) as exc:
            raise LLMTimeoutError("Gemini request timed out") from exc
        except (genai_errors.APIError, httpx2.HTTPError) as exc:
            code = getattr(exc, "code", None)
            suffix = f" (HTTP {code})" if code is not None else ""
            raise LLMProviderError(f"Gemini provider error{suffix}") from exc

        return self._to_response(response, structured=structured)

    def _to_response(self, response: Any, *, structured: bool) -> LLMResponse:
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMInvalidResponseError("Gemini returned no text")

        if not structured:
            return LLMResponse(
                content=text,
                model=getattr(response, "model_version", None) or self._model,
                usage=_usage(response),
            )

        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, ValueError) as exc:
            raise LLMInvalidResponseError("Gemini response was not valid JSON") from exc

        if not isinstance(payload, dict) or "result" not in payload:
            raise LLMInvalidResponseError("Gemini response missing result wrapper")

        result = payload["result"]
        if not isinstance(result, dict):
            raise LLMInvalidResponseError("Gemini result was not an object")

        return LLMResponse(
            content=json.dumps(result, ensure_ascii=False, separators=(",", ":")),
            model=getattr(response, "model_version", None) or self._model,
            usage=_usage(response),
        )


def _usage(response: Any) -> LLMUsage | None:
    usage_metadata = getattr(response, "usage_metadata", None)
    if usage_metadata is None:
        return None

    input_tokens = getattr(usage_metadata, "prompt_token_count", None)
    output_tokens = getattr(usage_metadata, "candidates_token_count", None)
    if input_tokens is None or output_tokens is None:
        return None

    return LLMUsage(input_tokens=input_tokens, output_tokens=output_tokens)
