import base64
import json
from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import TypeAdapter

from app.llm import (
    Clarification,
    LLMClient,
    LLMInvalidResponseError,
    LLMMessage,
    LLMProviderError,
    LLMRequest,
    LLMTimeoutError,
    LLMToolCallMessage,
    LLMToolResultMessage,
    Requirements,
    ToolCall,
    ToolDefinition,
    ToolResult,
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
    history: list[LLMMessage | LLMToolCallMessage | LLMToolResultMessage] | None = None,
    timeout_seconds: float = 30.0,
    response_schema: dict | None = SCHEMA,
    tools: list[ToolDefinition] | None = None,
    user_message: str | None = "I need a two-bedroom apartment for rent in Bole.",
) -> LLMRequest:
    return LLMRequest(
        system_prompt="System extraction instructions.",
        user_message=user_message,
        history=history or [],
        tools=tools or [],
        response_schema=response_schema,
        timeout_seconds=timeout_seconds,
    )


def gemini_response(
    text: str | None,
    *,
    model_version: str | None = MODEL,
    usage_metadata=None,
    function_calls=None,
):
    return SimpleNamespace(
        text=text,
        model_version=model_version,
        usage_metadata=usage_metadata,
        function_calls=function_calls,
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
    assert fake.models.last_config.tools is None
    assert fake.models.last_config.automatic_function_calling is None


def test_history_only_request_omits_the_final_user_message():
    fake = FakeClient(response=gemini_response("Plain answer."))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    adapter.complete(
        make_request(
            history=[LLMMessage(role="user", content="Previous message.")],
            response_schema=None,
            user_message=None,
        )
    )

    contents = fake.models.last_contents
    assert len(contents) == 1
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "Previous message."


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


def search_tool_definition() -> ToolDefinition:
    return ToolDefinition(
        name="search_properties",
        description="Search the property inventory.",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "area": {"type": "string"},
                "max_price": {"type": "integer"},
            },
        },
    )


def test_function_call_only_response_is_returned():
    fake = FakeClient(
        response=gemini_response(
            None,
            function_calls=[
                types.FunctionCall(
                    id="call-1",
                    name="search_properties",
                    args={"area": "Bole"},
                )
            ],
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(
        make_request(response_schema=None, tools=[search_tool_definition()])
    )

    assert result.content == ""
    assert result.tool_calls == [
        ToolCall(
            id="call-1",
            name="search_properties",
            arguments={"area": "Bole"},
        )
    ]


def test_text_and_function_calls_are_returned_together():
    fake = FakeClient(
        response=gemini_response(
            "I will search for that.",
            function_calls=[
                types.FunctionCall(
                    id="call-1",
                    name="search_properties",
                    args={"area": "Bole"},
                )
            ],
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(
        make_request(response_schema=None, tools=[search_tool_definition()])
    )

    assert result.content == "I will search for that."
    assert result.tool_calls[0].name == "search_properties"


def test_tool_definitions_are_sent_and_auto_execution_is_disabled():
    fake = FakeClient(response=gemini_response("Done."))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    adapter.complete(
        make_request(response_schema=None, tools=[search_tool_definition()])
    )

    config = fake.models.last_config
    declaration = config.tools[0].function_declarations[0]

    assert declaration.name == "search_properties"
    assert declaration.description == "Search the property inventory."
    assert declaration.parameters_json_schema == {
        "type": "object",
        "properties": {
            "area": {"type": "string"},
            "max_price": {"type": "integer"},
        },
    }
    assert config.automatic_function_calling.disable is True


def test_tool_call_thought_signature_is_preserved_in_provider_metadata():
    signature = b"opaque-gemini-signature"
    fake = FakeClient(
        response=SimpleNamespace(
            text=None,
            model_version=MODEL,
            usage_metadata=None,
            function_calls=None,
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="call-1",
                                    name="search_properties",
                                    args={"area": "Bole"},
                                ),
                                thought_signature=signature,
                            )
                        ]
                    )
                )
            ],
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(
        make_request(response_schema=None, tools=[search_tool_definition()])
    )

    assert result.tool_calls[0].provider_metadata == {
        "gemini_thought_signature": base64.b64encode(signature).decode("ascii")
    }


def test_tool_call_and_result_history_is_translated():
    signature = b"opaque-gemini-signature"
    history = [
        LLMMessage(role="user", content="Find a place."),
        LLMToolCallMessage(
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="search_properties",
                    arguments={"area": "Bole"},
                    provider_metadata={
                        "gemini_thought_signature": base64.b64encode(
                            signature
                        ).decode("ascii")
                    },
                )
            ]
        ),
        LLMToolResultMessage(
            tool_results=[
                ToolResult(
                    call_id="call-1",
                    name="search_properties",
                    result={"count": 1},
                )
            ]
        ),
    ]
    fake = FakeClient(response=gemini_response("Here is one result."))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    adapter.complete(
        make_request(
            history=history,
            response_schema=None,
            tools=[search_tool_definition()],
        )
    )

    contents = fake.models.last_contents
    assert [content.role for content in contents] == [
        "user",
        "model",
        "user",
        "user",
    ]
    assert contents[0].parts[0].text == "Find a place."
    assert contents[1].parts[0].function_call.id == "call-1"
    assert contents[1].parts[0].function_call.name == "search_properties"
    assert contents[1].parts[0].function_call.args == {"area": "Bole"}
    assert contents[1].parts[0].thought_signature == signature
    assert contents[2].parts[0].function_response.id == "call-1"
    assert contents[2].parts[0].function_response.name == "search_properties"
    assert contents[2].parts[0].function_response.response == {"count": 1}
    assert contents[3].parts[0].text == (
        "I need a two-bedroom apartment for rent in Bole."
    )


def test_legacy_unsigned_tool_history_is_dropped_for_gemini_3():
    history = [
        LLMMessage(role="user", content="Find a place."),
        LLMToolCallMessage(
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="search_properties",
                    arguments={"area": "Bole"},
                )
            ]
        ),
        LLMToolResultMessage(
            tool_results=[
                ToolResult(
                    call_id="call-1",
                    name="search_properties",
                    result={"count": 1},
                )
            ]
        ),
    ]
    fake = FakeClient(response=gemini_response("Let me try again."))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    adapter.complete(
        make_request(
            history=history,
            response_schema=None,
            tools=[search_tool_definition()],
            user_message="Try again.",
        )
    )

    contents = fake.models.last_contents
    assert [content.role for content in contents] == ["user", "user"]
    assert [content.parts[0].text for content in contents] == [
        "Find a place.",
        "Try again.",
    ]
    assert all(content.parts[0].function_call is None for content in contents)
    assert all(content.parts[0].function_response is None for content in contents)


def test_missing_function_call_ids_get_stable_fallback_ids():
    fake = FakeClient(
        response=gemini_response(
            None,
            function_calls=[
                types.FunctionCall(
                    name="search_properties",
                    args={"area": "Bole"},
                ),
                types.FunctionCall(
                    name="get_property",
                    args={"property_id": 1},
                ),
            ],
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    result = adapter.complete(
        make_request(response_schema=None, tools=[search_tool_definition()])
    )

    assert [call.id for call in result.tool_calls] == ["call-1", "call-2"]


@pytest.mark.parametrize(
    "raw_call",
    [
        SimpleNamespace(id="call-1", name="", args={}),
        SimpleNamespace(
            id="call-1",
            name="search_properties",
            args="not-a-dict",
        ),
    ],
)
def test_malformed_function_call_response_is_rejected(raw_call):
    fake = FakeClient(
        response=gemini_response(None, function_calls=[raw_call])
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMInvalidResponseError, match="function call"):
        adapter.complete(
            make_request(response_schema=None, tools=[search_tool_definition()])
        )


def test_malformed_function_call_collection_is_rejected():
    fake = FakeClient(
        response=gemini_response(None, function_calls="not-a-list")
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMInvalidResponseError, match="malformed function calls"):
        adapter.complete(
            make_request(response_schema=None, tools=[search_tool_definition()])
        )


def test_structured_request_rejects_tool_calls():
    fake = FakeClient(
        response=gemini_response(
            None,
            function_calls=[
                types.FunctionCall(
                    id="call-1",
                    name="search_properties",
                    args={"area": "Bole"},
                )
            ],
        )
    )
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMInvalidResponseError, match="structured"):
        adapter.complete(make_request(tools=[search_tool_definition()]))


def test_empty_response_without_text_or_tool_calls_is_rejected():
    fake = FakeClient(response=gemini_response(None))
    adapter = GeminiLLMClient(client=fake, model=MODEL)

    with pytest.raises(LLMInvalidResponseError, match="no text or tool calls"):
        adapter.complete(make_request(response_schema=None))
