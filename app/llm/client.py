"""Provider-independent LLM client contract."""

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class LLMMessage(BaseModel):
    """One prior message supplied as conversation history."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class LLMRequest(BaseModel):
    """Everything the application provides for one completion request."""

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(min_length=1)
    user_message: str = Field(min_length=1)
    history: list[LLMMessage] = Field(default_factory=list)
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
