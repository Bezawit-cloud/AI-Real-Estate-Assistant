"""Provider-independent LLM client contract."""

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class LLMMessage(BaseModel):
    """One prior message supplied as conversation history."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ToolDefinition(BaseModel):
    """Provider-neutral description of a tool the model may request."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters_json_schema: dict[str, Any]


class ToolCall(BaseModel):
    """Provider-neutral request from the model to invoke a tool."""

    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    name: str = Field(min_length=1)
    arguments: dict[str, Any]
    # Opaque provider continuation data (for example, Gemini thought
    # signatures) needed to replay a tool call on the next model turn.
    provider_metadata: dict[str, Any] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )


class ToolResult(BaseModel):
    """Provider-neutral result of executing a tool call."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    result: dict[str, Any]


class LLMToolCallMessage(BaseModel):
    """Assistant message containing one or more tool calls."""

    model_config = ConfigDict(extra="forbid")

    tool_calls: list[ToolCall] = Field(min_length=1)


class LLMToolResultMessage(BaseModel):
    """Backend message containing one or more tool results."""

    model_config = ConfigDict(extra="forbid")

    tool_results: list[ToolResult] = Field(min_length=1)


LLMHistoryMessage = LLMMessage | LLMToolCallMessage | LLMToolResultMessage


class LLMRequest(BaseModel):
    """Everything the application provides for one completion request."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(min_length=1)
    user_message: str | None = Field(default=None, min_length=1)
    history: list[LLMHistoryMessage] = Field(default_factory=list)
    tools: list[ToolDefinition] = Field(default_factory=list)
    response_schema: dict[str, Any] | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)


class LLMUsage(BaseModel):
    """Token counts reported by a provider."""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class LLMResponse(BaseModel):
    """Raw provider response; structured validation happens in extraction."""

    model_config = ConfigDict(extra="forbid")

    content: str
    model: str = Field(min_length=1)
    usage: LLMUsage | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


class LLMError(Exception):
    """Base class for failures raised by an LLM client."""


class LLMTimeoutError(LLMError):
    """The provider did not respond before the timeout."""


class LLMProviderError(LLMError):
    """The provider rejected or failed the request."""


class LLMInvalidResponseError(LLMError):
    """The provider response could not be parsed or validated."""


@runtime_checkable
class LLMClient(Protocol):
    """Contract shared by provider adapters and test doubles."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return one response or raise an ``LLMError``."""
        ...
