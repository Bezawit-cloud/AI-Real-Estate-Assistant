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
    LLMToolCallMessage,
    LLMToolResultMessage,
    LLMUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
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


def test_fake_client_can_return_tool_call_response():
    call = ToolCall(
        id="call-1",
        name="search_properties",
        arguments={"area": "Bole"},
    )
    response = LLMResponse(content="", model="fake", tool_calls=[call])
    fake = FakeLLMClient([response])

    result = fake.complete(make_request())

    assert result.tool_calls == [call]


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


def test_request_allows_history_only_without_user_message():
    request = LLMRequest(
        system_prompt="System.",
        history=[LLMMessage(role="user", content="Previous message.")],
    )

    assert request.user_message is None
    assert len(request.history) == 1



def valid_tool_definition_payload() -> dict:
    return {
        "name": "search_properties",
        "description": "Search the property inventory.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {"area": {"type": "string"}},
        },
    }


def test_tool_definition_accepts_valid_definition():
    definition = ToolDefinition(**valid_tool_definition_payload())

    assert definition.name == "search_properties"
    assert definition.description == "Search the property inventory."
    assert definition.parameters_json_schema == {
        "type": "object",
        "properties": {"area": {"type": "string"}},
    }


@pytest.mark.parametrize(
    "missing_field",
    ["name", "description", "parameters_json_schema"],
)
def test_tool_definition_requires_all_fields(missing_field):
    payload = valid_tool_definition_payload()
    del payload[missing_field]

    with pytest.raises(ValidationError):
        ToolDefinition(**payload)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("name", None),
        ("description", None),
        ("parameters_json_schema", "not-a-dict"),
    ],
)
def test_tool_definition_rejects_invalid_field_types(field_name, invalid_value):
    payload = valid_tool_definition_payload()
    payload[field_name] = invalid_value

    with pytest.raises(ValidationError):
        ToolDefinition(**payload)


@pytest.mark.parametrize("field_name", ["name", "description"])
def test_tool_definition_rejects_blank_text(field_name):
    payload = valid_tool_definition_payload()
    payload[field_name] = ""

    with pytest.raises(ValidationError):
        ToolDefinition(**payload)


def test_tool_definition_rejects_unknown_fields():
    payload = valid_tool_definition_payload()
    payload["unexpected"] = True

    with pytest.raises(ValidationError):
        ToolDefinition(**payload)


def valid_tool_call_payload() -> dict:
    return {
        "id": "call-1",
        "name": "search_properties",
        "arguments": {"area": "Bole", "max_price": 60_000},
    }


def test_tool_call_accepts_valid_call():
    call = ToolCall(**valid_tool_call_payload())

    assert call.id == "call-1"
    assert call.name == "search_properties"
    assert call.arguments == {"area": "Bole", "max_price": 60_000}


def test_tool_call_id_is_optional():
    call = ToolCall(name="search_properties", arguments={})

    assert call.id is None
    assert call.name == "search_properties"
    assert call.arguments == {}


@pytest.mark.parametrize("missing_field", ["name", "arguments"])
def test_tool_call_requires_name_and_arguments(missing_field):
    payload = valid_tool_call_payload()
    del payload[missing_field]

    with pytest.raises(ValidationError):
        ToolCall(**payload)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("id", []),
        ("name", None),
        ("arguments", "not-a-dict"),
    ],
)
def test_tool_call_rejects_invalid_field_types(field_name, invalid_value):
    payload = valid_tool_call_payload()
    payload[field_name] = invalid_value

    with pytest.raises(ValidationError):
        ToolCall(**payload)


def test_tool_call_rejects_blank_name():
    payload = valid_tool_call_payload()
    payload["name"] = ""

    with pytest.raises(ValidationError):
        ToolCall(**payload)


def test_tool_call_rejects_unknown_fields():
    payload = valid_tool_call_payload()
    payload["unexpected"] = True

    with pytest.raises(ValidationError):
        ToolCall(**payload)


def test_tool_call_provider_metadata_serializes_only_when_present():
    plain = ToolCall(**valid_tool_call_payload())
    enriched = ToolCall(
        **valid_tool_call_payload(),
        provider_metadata={"gemini_thought_signature": "c2ln"},
    )

    assert "provider_metadata" not in plain.model_dump(mode="json")
    assert enriched.model_dump(mode="json")["provider_metadata"] == {
        "gemini_thought_signature": "c2ln"
    }
    restored = ToolCall.model_validate(enriched.model_dump(mode="json"))
    assert restored == enriched


def test_text_only_response_remains_valid_with_empty_tool_calls():
    response = make_response("plain text")

    assert response.content == "plain text"
    assert response.model == "fake"
    assert response.usage == LLMUsage(input_tokens=10, output_tokens=5)
    assert response.tool_calls == []


def test_response_accepts_one_tool_call():
    call = ToolCall(
        id="call-1",
        name="search_properties",
        arguments={"area": "Bole"},
    )

    response = LLMResponse(content="", model="fake", tool_calls=[call])

    assert response.content == ""
    assert response.model == "fake"
    assert response.usage is None
    assert response.tool_calls == [call]


def test_response_accepts_multiple_tool_calls():
    calls = [
        ToolCall(name="search_properties", arguments={"area": "Bole"}),
        ToolCall(name="get_property", arguments={"property_id": 1}),
    ]

    response = LLMResponse(content="", model="fake", tool_calls=calls)

    assert response.tool_calls == calls


def test_response_tool_calls_default_to_empty_list():
    response = LLMResponse(content="hello", model="fake")

    assert response.tool_calls == []


@pytest.mark.parametrize(
    "tool_calls",
    [
        "not-a-list",
        [{"name": "", "arguments": {}}],
        [{"name": "search_properties"}],
    ],
)
def test_response_rejects_invalid_tool_call_data(tool_calls):
    with pytest.raises(ValidationError):
        LLMResponse(content="hello", model="fake", tool_calls=tool_calls)


def valid_tool_result_payload() -> dict:
    return {
        "call_id": "call-1",
        "name": "search_properties",
        "result": {"count": 1, "property_ids": [346]},
    }


def test_tool_result_accepts_valid_result():
    tool_result = ToolResult(**valid_tool_result_payload())

    assert tool_result.call_id == "call-1"
    assert tool_result.name == "search_properties"
    assert tool_result.result == {"count": 1, "property_ids": [346]}


@pytest.mark.parametrize(
    "missing_field",
    ["call_id", "name", "result"],
)
def test_tool_result_requires_all_fields(missing_field):
    payload = valid_tool_result_payload()
    del payload[missing_field]

    with pytest.raises(ValidationError):
        ToolResult(**payload)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("call_id", []),
        ("name", None),
        ("result", "not-a-dict"),
    ],
)
def test_tool_result_rejects_invalid_field_types(field_name, invalid_value):
    payload = valid_tool_result_payload()
    payload[field_name] = invalid_value

    with pytest.raises(ValidationError):
        ToolResult(**payload)


@pytest.mark.parametrize("field_name", ["call_id", "name"])
def test_tool_result_rejects_empty_identifiers(field_name):
    payload = valid_tool_result_payload()
    payload[field_name] = ""

    with pytest.raises(ValidationError):
        ToolResult(**payload)


def test_tool_result_rejects_unknown_fields():
    payload = valid_tool_result_payload()
    payload["unexpected"] = True

    with pytest.raises(ValidationError):
        ToolResult(**payload)


def test_tool_call_message_accepts_valid_tool_calls():
    calls = [
        ToolCall(id="call-1", name="search_properties", arguments={"area": "Bole"}),
        ToolCall(id="call-2", name="get_property", arguments={"property_id": 1}),
    ]

    message = LLMToolCallMessage(tool_calls=calls)

    assert message.tool_calls == calls


def test_tool_call_message_requires_tool_calls():
    with pytest.raises(ValidationError):
        LLMToolCallMessage()


def test_tool_call_message_rejects_empty_tool_calls():
    with pytest.raises(ValidationError):
        LLMToolCallMessage(tool_calls=[])


@pytest.mark.parametrize(
    "tool_calls",
    [
        "not-a-list",
        [{"name": "", "arguments": {}}],
        [{"name": "search_properties"}],
    ],
)
def test_tool_call_message_rejects_invalid_nested_data(tool_calls):
    with pytest.raises(ValidationError):
        LLMToolCallMessage(tool_calls=tool_calls)


def test_tool_call_message_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        LLMToolCallMessage(
            tool_calls=[ToolCall(name="search_properties", arguments={})],
            unexpected=True,
        )


def test_tool_result_message_accepts_valid_tool_results():
    results = [
        ToolResult(
            call_id="call-1",
            name="search_properties",
            result={"count": 1},
        ),
        ToolResult(
            call_id="call-2",
            name="get_property",
            result={"property_id": 1},
        ),
    ]

    message = LLMToolResultMessage(tool_results=results)

    assert message.tool_results == results


def test_tool_result_message_requires_tool_results():
    with pytest.raises(ValidationError):
        LLMToolResultMessage()


def test_tool_result_message_rejects_empty_tool_results():
    with pytest.raises(ValidationError):
        LLMToolResultMessage(tool_results=[])


@pytest.mark.parametrize(
    "tool_results",
    [
        "not-a-list",
        [{"call_id": "", "name": "search_properties", "result": {}}],
        [{"call_id": "call-1", "name": "search_properties"}],
    ],
)
def test_tool_result_message_rejects_invalid_nested_data(tool_results):
    with pytest.raises(ValidationError):
        LLMToolResultMessage(tool_results=tool_results)


def test_tool_result_message_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        LLMToolResultMessage(
            tool_results=[
                ToolResult(
                    call_id="call-1",
                    name="search_properties",
                    result={"count": 1},
                )
            ],
            unexpected=True,
        )


def test_request_accepts_mixed_history_message_types():
    call_message = LLMToolCallMessage(
        tool_calls=[ToolCall(name="search_properties", arguments={})]
    )
    result_message = LLMToolResultMessage(
        tool_results=[
            ToolResult(call_id="call-1", name="search_properties", result={})
        ]
    )

    request = LLMRequest(
        system_prompt="System.",
        user_message="Continue.",
        history=[
            LLMMessage(role="user", content="Find a property."),
            call_message,
            result_message,
        ],
    )

    assert isinstance(request.history[0], LLMMessage)
    assert isinstance(request.history[1], LLMToolCallMessage)
    assert isinstance(request.history[2], LLMToolResultMessage)


def test_request_rejects_unknown_history_message_shape():
    with pytest.raises(ValidationError):
        LLMRequest(
            system_prompt="System.",
            user_message="Continue.",
            history=[{"role": "tool", "content": "not a supported message"}],
        )


def test_request_tools_default_to_empty_list():
    request = make_request()

    assert request.tools == []


def test_request_accepts_tool_definitions():
    definition = ToolDefinition(**valid_tool_definition_payload())
    request = LLMRequest(
        system_prompt="System.",
        user_message="Find a property.",
        tools=[definition],
    )

    assert request.tools == [definition]
