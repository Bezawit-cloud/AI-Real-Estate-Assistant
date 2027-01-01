"""Google Gemini adapter for the provider-independent LLM client contract."""

import base64
import json
import os
from typing import Any

import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

# Importing the project config loads the repository .env into os.environ,
# matching how the rest of the app reads configuration.
from app import config as _project_config  # noqa: F401
from app.llm.client import (
    LLMHistoryMessage,
    LLMInvalidResponseError,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMToolCallMessage,
    LLMToolResultMessage,
    LLMUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
)

DEFAULT_MODEL = "gemini-3.8-flash"
_THOUGHT_SIGNATURE_KEY = "gemini_thought_signature"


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


def _build_tools(tools: list[ToolDefinition]) -> list[types.Tool]:
    """Convert provider-neutral definitions into Gemini declarations."""
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=_sanitize_schema(
                        tool.parameters_json_schema
                    ),
                )
                for tool in tools
            ]
        )
    ]


def _requires_thought_signatures(model: str) -> bool:
    normalized = model.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized.removeprefix("models/")
    return normalized.startswith("gemini-3")


def _encode_thought_signature(value: Any) -> str | None:
    if isinstance(value, bytes):
        if not value:
            return None
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, str):
        if not value:
            return None
        return base64.b64encode(value.encode("utf-8")).decode("ascii")
    return None


def _thought_signature_bytes(call: ToolCall) -> bytes | None:
    metadata = call.provider_metadata or {}
    encoded = metadata.get(_THOUGHT_SIGNATURE_KEY)
    if not isinstance(encoded, str) or not encoded:
        return None
    try:
        return base64.b64decode(encoded.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError):
        return None


def _to_function_call_part(call: ToolCall) -> types.Part:
    function_call = types.FunctionCall(
        id=call.id,
        name=call.name,
        args=call.arguments,
    )
    signature = _thought_signature_bytes(call)
    if signature is None:
        return types.Part(function_call=function_call)
    return types.Part(
        function_call=function_call,
        thought_signature=signature,
    )


def _filter_unsigned_tool_history(
    messages: list[LLMHistoryMessage],
) -> list[LLMHistoryMessage]:
    """Drop legacy un-signed tool pairs that Gemini 3 cannot replay."""
    filtered: list[LLMHistoryMessage] = []
    allowed_call_ids: set[str] = set()

    for message in messages:
        if isinstance(message, LLMToolCallMessage):
            signed_calls = [
                call
                for call in message.tool_calls
                if _thought_signature_bytes(call) is not None
            ]
            if not signed_calls:
                continue
            if len(signed_calls) != len(message.tool_calls):
                message = LLMToolCallMessage(tool_calls=signed_calls)
            allowed_call_ids.update(
                call.id for call in signed_calls if call.id is not None
            )
            filtered.append(message)
        elif isinstance(message, LLMToolResultMessage):
            results = [
                result
                for result in message.tool_results
                if result.call_id in allowed_call_ids
            ]
            if results:
                filtered.append(LLMToolResultMessage(tool_results=results))
        else:
            filtered.append(message)

    return filtered


def _to_function_response(result: ToolResult) -> types.FunctionResponse:
    return types.FunctionResponse(
        id=result.call_id,
        name=result.name,
        response=result.result,
    )


def _build_contents(
    request: LLMRequest,
    *,
    require_thought_signatures: bool = False,
) -> list[types.Content]:
    contents: list[types.Content] = []
    history = list(request.history)
    if require_thought_signatures:
        history = _filter_unsigned_tool_history(history)

    for message in history:
        if isinstance(message, LLMMessage):
            contents.append(
                types.Content(
                    role="user" if message.role == "user" else "model",
                    parts=[types.Part.from_text(text=message.content)],
                )
            )
        elif isinstance(message, LLMToolCallMessage):
            contents.append(
                types.Content(
                    role="model",
                    parts=[
                        _to_function_call_part(call)
                        for call in message.tool_calls
                    ],
                )
            )
        elif isinstance(message, LLMToolResultMessage):
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(function_response=_to_function_response(result))
                        for result in message.tool_results
                    ],
                )
            )
        else:
            raise ValueError(
                f"Unsupported history message type: {type(message).__name__}"
            )

    if request.user_message is not None:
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
    if request.tools:
        config["tools"] = _build_tools(request.tools)
        # Our backend owns tool execution and permission checks.
        config["automatic_function_calling"] = (
            types.AutomaticFunctionCallingConfig(disable=True)
        )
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
                contents=_build_contents(
                    request,
                    require_thought_signatures=_requires_thought_signatures(
                        self._model
                    ),
                ),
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
        if text is not None and not isinstance(text, str):
            raise LLMInvalidResponseError("Gemini returned non-text content")

        tool_calls = _extract_tool_calls(response)
        if structured and tool_calls:
            raise LLMInvalidResponseError(
                "Gemini returned tool calls for a structured request"
            )

        if tool_calls:
            return LLMResponse(
                content=text or "",
                model=getattr(response, "model_version", None) or self._model,
                usage=_usage(response),
                tool_calls=tool_calls,
            )

        if not isinstance(text, str) or not text.strip():
            raise LLMInvalidResponseError("Gemini returned no text or tool calls")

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


def _response_function_call_parts(
    response: Any,
) -> list[tuple[Any, Any]] | None:
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, (list, tuple)) or not candidates:
        return None
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None)
    if not isinstance(parts, list):
        return None
    return [
        (part.function_call, getattr(part, "thought_signature", None))
        for part in parts
        if getattr(part, "function_call", None) is not None
    ]


def _extract_tool_calls(response: Any) -> list[ToolCall]:
    raw_call_parts = _response_function_call_parts(response)
    if raw_call_parts is None:
        raw_calls = getattr(response, "function_calls", None)
        if raw_calls is None:
            return []
        if not isinstance(raw_calls, list):
            raise LLMInvalidResponseError(
                "Gemini returned malformed function calls"
            )
        raw_call_parts = [(raw_call, None) for raw_call in raw_calls]

    calls: list[ToolCall] = []
    for index, (raw_call, raw_signature) in enumerate(
        raw_call_parts,
        start=1,
    ):
        arguments = getattr(raw_call, "args", None)
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise LLMInvalidResponseError(
                "Gemini function call arguments were not an object"
            )

        encoded_signature = _encode_thought_signature(raw_signature)
        provider_metadata = (
            {_THOUGHT_SIGNATURE_KEY: encoded_signature}
            if encoded_signature is not None
            else None
        )
        try:
            calls.append(
                ToolCall(
                    id=getattr(raw_call, "id", None) or f"call-{index}",
                    name=getattr(raw_call, "name", None),
                    arguments=arguments,
                    provider_metadata=provider_metadata,
                )
            )
        except ValidationError as exc:
            raise LLMInvalidResponseError(
                "Gemini returned an invalid function call"
            ) from exc

    return calls


def _usage(response: Any) -> LLMUsage | None:
    usage_metadata = getattr(response, "usage_metadata", None)
    if usage_metadata is None:
        return None

    input_tokens = getattr(usage_metadata, "prompt_token_count", None)
    output_tokens = getattr(usage_metadata, "candidates_token_count", None)
    if input_tokens is None or output_tokens is None:
        return None

    return LLMUsage(input_tokens=input_tokens, output_tokens=output_tokens)
