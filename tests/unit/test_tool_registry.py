import json

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.agent import (
    RegisteredTool,
    ToolContext,
    ToolExecutionError,
    ToolRegistry,
)
from app.llm.client import ToolCall, ToolDefinition, ToolResult


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)


def make_handler(calls: list[BaseModel]):
    def handler(arguments: EchoArgs, context: ToolContext) -> dict:
        calls.append(arguments)
        return {"echo": arguments.text}

    return handler


def make_registry(*, allowed=("echo",), calls=None):
    calls = calls if calls is not None else []
    registry = ToolRegistry(allowed_tools=allowed)
    registry.register(
        RegisteredTool(
            name="echo",
            description="Echo the supplied text.",
            arguments_model=EchoArgs,
            handler=make_handler(calls),
        )
    )
    return registry


def test_registration_and_lookup():
    registry = make_registry()

    tool = registry.get("echo")

    assert tool is not None
    assert tool.name == "echo"
    assert tool.description == "Echo the supplied text."
    assert tool.arguments_model is EchoArgs
    assert registry.get("missing") is None


def test_duplicate_registration_is_rejected():
    registry = make_registry()
    original = registry.get("echo")

    with pytest.raises(ValueError, match="already registered"):
        registry.register(
            RegisteredTool(
                name="echo",
                description="A second echo tool.",
                arguments_model=EchoArgs,
                handler=make_handler([]),
            )
        )

    assert registry.get("echo") is original


def test_definitions_include_only_authorized_tools():
    registry = make_registry()
    registry.register(
        RegisteredTool(
            name="other",
            description="Another tool.",
            arguments_model=EchoArgs,
            handler=make_handler([]),
        )
    )

    definitions = registry.definitions()

    assert [definition.name for definition in definitions] == ["echo"]
    assert isinstance(definitions[0], ToolDefinition)
    assert definitions[0].description == "Echo the supplied text."
    assert definitions[0].parameters_json_schema == EchoArgs.model_json_schema()


def test_unknown_tool_returns_structured_error():
    registry = make_registry()

    result = registry.execute(
        ToolCall(id="call-1", name="missing", arguments={})
    )

    assert isinstance(result, ToolResult)
    assert result.call_id == "call-1"
    assert result.name == "missing"
    assert result.result == {
        "status": "error",
        "error": {
            "code": "unknown_tool",
            "message": "Unknown tool.",
        },
    }


def test_valid_arguments_execute_the_handler():
    calls = []
    registry = make_registry(calls=calls)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name="echo",
            arguments={"text": "hello"},
        )
    )

    assert result.result == {
        "status": "ok",
        "data": {"echo": "hello"},
    }
    assert len(calls) == 1
    assert isinstance(calls[0], EchoArgs)
    assert calls[0].text == "hello"


def test_missing_tool_call_id_gets_a_fallback():
    registry = make_registry()

    result = registry.execute(ToolCall(name="echo", arguments={"text": "hello"}))

    assert result.call_id == "call-echo"


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"text": ["not", "a", "string"]},
        {"text": "hello", "unexpected": True},
    ],
)
def test_invalid_arguments_are_rejected_without_calling_the_handler(arguments):
    calls = []
    registry = make_registry(calls=calls)

    result = registry.execute(
        ToolCall(id="call-1", name="echo", arguments=arguments)
    )

    assert result.result["status"] == "error"
    assert result.result["error"]["code"] == "invalid_arguments"
    assert result.result["error"]["details"]
    assert calls == []


def test_unauthorized_tool_is_rejected_without_calling_the_handler():
    calls = []
    registry = make_registry(allowed=("other",), calls=calls)

    result = registry.execute(
        ToolCall(id="call-1", name="echo", arguments={"text": "hello"})
    )

    assert result.result == {
        "status": "error",
        "error": {
            "code": "permission_denied",
            "message": "Tool is not permitted.",
        },
    }
    assert calls == []


def test_permission_is_checked_before_argument_validation():
    calls = []
    registry = make_registry(allowed=("other",), calls=calls)

    result = registry.execute(
        ToolCall(id="call-1", name="echo", arguments={})
    )

    assert result.result["error"]["code"] == "permission_denied"
    assert calls == []


def test_handler_exceptions_do_not_leak_internal_details():
    def failing_handler(arguments: EchoArgs, context: ToolContext) -> dict:
        raise RuntimeError("internal database password is secret")

    registry = ToolRegistry(allowed_tools={"echo"})
    registry.register(
        RegisteredTool(
            name="echo",
            description="Failing tool.",
            arguments_model=EchoArgs,
            handler=failing_handler,
        )
    )

    result = registry.execute(
        ToolCall(id="call-1", name="echo", arguments={"text": "hello"})
    )

    assert result.result == {
        "status": "error",
        "error": {
            "code": "handler_error",
            "message": "Tool execution failed.",
        },
    }
    serialized = json.dumps(result.result)
    assert "internal database password" not in serialized
    assert "RuntimeError" not in serialized


def test_non_dictionary_handler_results_are_rejected():
    def bad_handler(arguments: EchoArgs, context: ToolContext) -> list:
        return ["not", "a", "dict"]

    registry = ToolRegistry(allowed_tools={"echo"})
    registry.register(
        RegisteredTool(
            name="echo",
            description="Bad result tool.",
            arguments_model=EchoArgs,
            handler=bad_handler,
        )
    )

    result = registry.execute(
        ToolCall(id="call-1", name="echo", arguments={"text": "hello"})
    )

    assert result.result["error"]["code"] == "handler_error"


def test_trusted_context_is_passed_to_the_handler():
    seen = []

    def handler(arguments: EchoArgs, context: ToolContext) -> dict:
        seen.append(context)
        return {"text": arguments.text}

    registry = ToolRegistry(allowed_tools={"echo"})
    registry.register(
        RegisteredTool(
            name="echo",
            description="Context-aware tool.",
            arguments_model=EchoArgs,
            handler=handler,
        )
    )

    result = registry.execute(
        ToolCall(id="call-1", name="echo", arguments={"text": "hello"}),
        context=ToolContext(consent_id=42),
    )

    assert result.result["status"] == "ok"
    assert seen == [ToolContext(consent_id=42)]


def test_tool_execution_error_is_returned_safely():
    def handler(arguments: EchoArgs, context: ToolContext) -> dict:
        raise ToolExecutionError(
            code="consent_required",
            message="Consent is required before saving a lead.",
        )

    registry = ToolRegistry(allowed_tools={"echo"})
    registry.register(
        RegisteredTool(
            name="echo",
            description="Consent-gated tool.",
            arguments_model=EchoArgs,
            handler=handler,
        )
    )

    result = registry.execute(
        ToolCall(id="call-1", name="echo", arguments={"text": "hello"})
    )

    assert result.result == {
        "status": "error",
        "error": {
            "code": "consent_required",
            "message": "Consent is required before saving a lead.",
        },
    }
