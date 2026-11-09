import json
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors as genai_errors
from pydantic import TypeAdapter

from app.llm import (
    Clarification,
    LLMClient,
    LLMInvalidResponseError,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    LLMTimeoutError,
    Requirements,
)
from app.llm.gemini import GeminiLLMClient
from app.llm.requirements import ExtractionResult

SCHEMA = TypeAdapter(ExtractionResult).json_schema()
MODEL = "gemini-3.8-flash"


class FakeModels:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.last_model: str | None = None
        self.last_contents = None
        self.last_config = None

    def generate_content(self, *, model, contents, config):
        self.last_model = model
        self.last_contents = contents
        self.last_config = config
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.models = FakeModels(response, error)


def make_request(
    *,
    history: list[LLMMessage] | None = None,
    timeout_seconds: float = 30.0,
    response_schema: dict | None = SCHEMA,
) -> LLMRequest:
    return LLMRequest(
        system_prompt="System extraction instructions.",
        user_message="I need a two-bedroom apartment for rent in Bole.",
        history=history or [],
        response_schema=response_schema,
        timeout_seconds=timeout_seconds,
    )


def gemini_response(
    text: str,
    *,
    model_version: str | None = MODEL,
    usage_metadata=None,
):
    return SimpleNamespace(
        text=text,
        model_version=model_version,
        usage_metadata=usage_metadata,
    )


def wrapped(value: dict) -> str:
    return json.dumps({"result": value})


def requirements_value(**overrides) -> dict:
    value = {
        "area": "Bole",
        "min_budget_etb": None,
        "max_budget_etb": 50_000,
        "property_type": "apartment",
        "bedrooms": 2,
        "listing_type": "rent",
        "furnished": None,
    }
    value.update(overrides)
    return value


def test_adapter_satisfies_llm_client_protocol():
    adapter = GeminiLLMClient(client=FakeClient(), model=MODEL)

    assert isinstance(adapter, LLMClient)


def test_successful_requirements_response_is_unwrapped():
    fake = FakeClient(
        response=gemini_response(wrapped(requirements_value())),
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(make_request())

    assert result.model == MODEL
    assert Requirements.model_validate_json(result.content) == Requirements(
        **requirements_value()
    )


def test_successful_clarification_response_is_unwrapped():
    fake = FakeClient(
        response=gemini_response(
            wrapped({"question": "Are you looking to buy or rent?"})
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(make_request())

    assert Clarification.model_validate_json(result.content) == Clarification(
        question="Are you looking to buy or rent?"
    )


def test_system_instructions_and_history_are_mapped_to_contents():
    history = [
        LLMMessage(role="user", content="Hello."),
        LLMMessage(role="assistant", content="How can I help?"),
    ]
    fake = FakeClient(
        response=gemini_response(wrapped(requirements_value())),
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    adapter.complete(make_request(history=history))

    assert fake.models.last_config.system_instruction == "System extraction instructions."
    assert [content.role for content in fake.models.last_contents] == [
        "user",
        "model",
        "user",
    ]
    assert [content.parts[0].text for content in fake.models.last_contents] == [
        "Hello.",
        "How can I help?",
        "I need a two-bedroom apartment for rent in Bole.",
    ]


def test_schema_is_wrapped_and_sanitized_for_gemini():
    fake = FakeClient(
        response=gemini_response(wrapped(requirements_value())),
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    adapter.complete(make_request())

    schema = fake.models.last_config.response_json_schema
    assert schema["type"] == "object"
    assert schema["required"] == ["result"]
    assert schema["additionalProperties"] is False
    assert "anyOf" in schema["properties"]["result"]
    assert "$defs" in schema
    assert fake.models.last_config.temperature == 0.0

    serialized = json.dumps(schema)
    assert '"default"' not in serialized
    assert '"minLength"' not in serialized
    assert '"exclusiveMinimum"' not in serialized
    assert '"minimum": 1' in serialized


def test_timeout_is_passed_in_milliseconds():
    fake = FakeClient(
        response=gemini_response(wrapped(requirements_value())),
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    adapter.complete(make_request(timeout_seconds=1.5))

    assert fake.models.last_config.http_options.timeout == 1500


def test_token_usage_is_mapped_when_available():
    usage = SimpleNamespace(prompt_token_count=123, candidates_token_count=45)
    fake = FakeClient(
        response=gemini_response(wrapped(requirements_value()), usage_metadata=usage),
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(make_request())

    assert result.usage is not None
    assert result.usage.input_tokens == 123
    assert result.usage.output_tokens == 45


def test_missing_token_usage_is_none():
    fake = FakeClient(
        response=gemini_response(wrapped(requirements_value()), usage_metadata=None),
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(make_request())

    assert result.usage is None


def test_response_model_falls_back_to_configured_model():
    fake = FakeClient(
        response=gemini_response(
            wrapped(requirements_value()),
            model_version=None,
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(make_request())

    assert result.model == MODEL


def test_timeout_maps_to_llm_timeout_error():
    fake = FakeClient(error=httpx2.ConnectTimeout("timed out"))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMTimeoutError, match="timed out"):
        adapter.complete(make_request())


def test_provider_api_error_maps_to_llm_provider_error():
    fake = FakeClient(
        error=genai_errors.ServerError(
            503,
            {"error": {"message": "provider unavailable"}},
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMProviderError, match="Gemini provider error \\(HTTP 503\\)"):
        adapter.complete(make_request())


def test_provider_transport_error_maps_to_llm_provider_error():
    fake = FakeClient(error=httpx2.ConnectError("connection failed"))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMProviderError, match="Gemini provider error"):
        adapter.complete(make_request())


def test_malformed_json_response_raises_invalid_response_error():
    fake = FakeClient(response=gemini_response("not valid json"))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMInvalidResponseError, match="not valid JSON"):
        adapter.complete(make_request())


def test_response_without_result_wrapper_raises_invalid_response_error():
    fake = FakeClient(
        response=gemini_response(json.dumps({"requirements": requirements_value()}))
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMInvalidResponseError, match="result"):
        adapter.complete(make_request())


def test_unstructured_response_is_returned_as_raw_text():
    fake = FakeClient(response=gemini_response("Plain answer, not JSON."))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(make_request(response_schema=None))

    assert result.content == "Plain answer, not JSON."
    assert fake.models.last_config.response_json_schema is None
    assert fake.models.last_config.response_mime_type is None


def test_missing_api_key_raises_provider_error(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(LLMProviderError, match="LLM_API_KEY"):
        GeminiLLMClient()


def test_client_reads_api_key_from_environment(monkeypatch):
    captured = {}

    def fake_client_factory(*, api_key: str):
        captured["api_key"] = api_key
        return FakeClient()

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr("app.llm.gemini.genai.Client", fake_client_factory)

    GeminiLLMClient()

    assert captured["api_key"] == "test-key"


def test_model_is_configurable_through_environment(monkeypatch):
    fake = FakeClient(
        response=gemini_response(wrapped(requirements_value())),
    )
    monkeypatch.setenv("LLM_MODEL", "custom-gemini-model")

    adapter = GeminiLLMClient(client=fake)
    adapter.complete(make_request())

    assert fake.models.last_model == "custom-gemini-model"
