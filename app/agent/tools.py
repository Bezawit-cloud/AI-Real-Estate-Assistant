"""Tool registry, argument validation, and permission enforcement."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm.client import ToolCall, ToolDefinition, ToolResult
from app.preferences import PreferenceValues

ToolHandler = Callable[[BaseModel, "ToolContext"], dict[str, Any]]


@dataclass(frozen=True)
class ToolContext:
    """Trusted execution state supplied by the backend, never by the model."""

    consent_id: int | None = None
    conversation_id: str | None = None
    contact_storage_authorized: bool = False
    preferences: PreferenceValues | None = None


class ToolExecutionError(Exception):
    """A safe business-level tool failure that may be returned to the model."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RegisteredTool:
    """A tool the backend may expose to the model."""

    name: str
    description: str
    arguments_model: type[BaseModel]
    handler: ToolHandler


class ToolRegistry:
    """Register tools, expose authorized definitions, and execute calls safely."""

    def __init__(self, *, allowed_tools: Iterable[str]) -> None:
        self._allowed_tools = frozenset(allowed_tools)
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        if not tool.name.strip():
            raise ValueError("Tool name must not be blank.")
        if not tool.description.strip():
            raise ValueError("Tool description must not be blank.")
        if not isinstance(tool.arguments_model, type) or not issubclass(
            tool.arguments_model, BaseModel
        ):
            raise TypeError("Tool arguments_model must be a Pydantic model.")
        if not callable(tool.handler):
            raise TypeError("Tool handler must be callable.")
        if tool.name in self._tools:
            raise ValueError(f"Tool {tool.name!r} is already registered.")

        self._tools[tool.name] = tool

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def definitions(self) -> list[ToolDefinition]:
        """Return only tools the model is allowed to request."""
        return [
            ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.arguments_model.model_json_schema(),
            )
            for name, tool in sorted(self._tools.items())
            if name in self._allowed_tools
        ]

    def execute(
        self,
        call: ToolCall,
        *,
        context: ToolContext | None = None,
    ) -> ToolResult:
        """Validate, authorize, and execute one provider-neutral tool call."""
        execution_context = context or ToolContext()
        call_id = call.id or f"call-{call.name}"
        tool = self._tools.get(call.name)

        if tool is None:
            return _error_result(
                call_id=call_id,
                name=call.name,
                code="unknown_tool",
                message="Unknown tool.",
            )

        # Check permission before validation so unauthorized callers cannot
        # probe argument schemas or reach the handler.
        if call.name not in self._allowed_tools:
            return _error_result(
                call_id=call_id,
                name=call.name,
                code="permission_denied",
                message="Tool is not permitted.",
            )

        try:
            arguments = tool.arguments_model.model_validate(call.arguments)
        except ValidationError as exc:
            return _error_result(
                call_id=call_id,
                name=call.name,
                code="invalid_arguments",
                message="Invalid arguments.",
                details=_validation_details(exc),
            )

        try:
            handler_result = tool.handler(arguments, execution_context)
        except ToolExecutionError as exc:
            return _error_result(
                call_id=call_id,
                name=call.name,
                code=exc.code,
                message=exc.message,
            )
        except Exception:
            # Deliberately hide exception text and type from the model.
            return _error_result(
                call_id=call_id,
                name=call.name,
                code="handler_error",
                message="Tool execution failed.",
            )

        if not isinstance(handler_result, dict):
            return _error_result(
                call_id=call_id,
                name=call.name,
                code="handler_error",
                message="Tool returned an invalid result.",
            )

        return ToolResult(
            call_id=call_id,
            name=call.name,
            result={"status": "ok", "data": handler_result},
        )


def _error_result(
    *,
    call_id: str,
    name: str,
    code: str,
    message: str,
    details: list[dict[str, str]] | None = None,
) -> ToolResult:
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return ToolResult(
        call_id=call_id,
        name=name,
        result={"status": "error", "error": error},
    )


def _validation_details(exc: ValidationError) -> list[dict[str, str]]:
    """Return field-level messages without echoing submitted values."""
    return [
        {
            "field": ".".join(str(part) for part in error["loc"]),
            "message": error["msg"],
        }
        for error in exc.errors(include_input=False, include_url=False)
    ]
