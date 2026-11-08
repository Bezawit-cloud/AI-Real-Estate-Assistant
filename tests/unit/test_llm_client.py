import pytest
from pydantic import ValidationError

from app.llm import (
    FakeLLMClient,
    LLMClient,
    LLMInvalidResponseError,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)


def make_request() -> LLMRequest:
    return LLMRequest(
        system_prompt="Extract property requirements.",
        user_message="I need a two-bedroom apartment in Bole.",
        history=[
            LLMMessage(role="user", content="Hello."),
            LLMMessage(role="assistant", content="How can I help?"),
        ],
        response_schema={"type": "object"},
        timeout_seconds=5,
    )


def make_response(content: str, model: str = "fake") -> LLMResponse:
    return LLMResponse(
        content=content,
        model=model,
        usage=LLMUsage(input_tokens=10, output_tokens=5),
    )


def test_fake_client_implements_llm_client_interface():
    fake = FakeLLMClient([])

    assert isinstance(fake, LLMClient)


def test_fake_client_returns_valid_predefined_response():
    response = make_response('{"area": "Bole"}')
    fake = FakeLLMClient([response])
    request = make_request()

    assert fake.complete(request) == response
    assert fake.requests == [request]


def test_fake_client_returns_multiple_responses_in_order():
    first = make_response("first")
    second = make_response("second")
    fake = FakeLLMClient([first, second])
    request = make_request()

    assert fake.complete(request).content == "first"
    assert fake.complete(request).content == "second"
    assert len(fake.requests) == 2


def test_fake_client_can_return_malformed_output():
    malformed = make_response("{not valid json")
    fake = FakeLLMClient([malformed])

    assert fake.complete(make_request()).content == "{not valid json"


def test_fake_client_can_raise_invalid_response_error():
    fake = FakeLLMClient([LLMInvalidResponseError("invalid structured output")])

    with pytest.raises(LLMInvalidResponseError, match="invalid structured output"):
        fake.complete(make_request())


def test_fake_client_can_simulate_timeout():
    fake = FakeLLMClient([LLMTimeoutError("provider timed out")])

    with pytest.raises(LLMTimeoutError, match="provider timed out"):
        fake.complete(make_request())


def test_fake_client_can_simulate_provider_error():
    fake = FakeLLMClient([LLMProviderError("provider unavailable")])

    with pytest.raises(LLMProviderError, match="provider unavailable"):
        fake.complete(make_request())


def test_fake_client_fails_when_no_outcomes_remain():
    fake = FakeLLMClient([])

    with pytest.raises(LLMProviderError, match="no remaining outcomes"):
        fake.complete(make_request())


def test_request_preserves_history_schema_and_timeout():
    request = make_request()

    assert [message.role for message in request.history] == ["user", "assistant"]
    assert request.history[0].content == "Hello."
    assert request.response_schema == {"type": "object"}
    assert request.timeout_seconds == 5


def test_request_requires_system_and_user_messages():
    with pytest.raises(ValidationError):
        LLMRequest(system_prompt="", user_message="")
