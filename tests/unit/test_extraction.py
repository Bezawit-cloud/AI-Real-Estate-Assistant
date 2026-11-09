import json

import pytest

from app.llm import (
    Clarification,
    FakeLLMClient,
    LLMInvalidResponseError,
    LLMMessage,
    LLMProviderError,
    LLMResponse,
    LLMTimeoutError,
    Requirements,
    extract_requirements,
)


def requirements_json(**overrides) -> str:
    value = {
        "area": None,
        "min_budget_etb": None,
        "max_budget_etb": None,
        "property_type": None,
        "bedrooms": None,
        "listing_type": None,
        "furnished": None,
    }
    value.update(overrides)
    return json.dumps(value)


def clarification_json(question: str) -> str:
    return json.dumps({"question": question})


def response(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="fake")


def make_history() -> list[LLMMessage]:
    return [
        LLMMessage(role="user", content="Hello."),
        LLMMessage(role="assistant", content="How can I help?"),
    ]


def test_valid_requirements_are_returned():
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    property_type="apartment",
                    bedrooms=2,
                    listing_type="sale",
                )
            )
        ]
    )

    result = extract_requirements(
        "I need a two-bedroom apartment for sale in Bole under 8M.",
        client=client,
    )

    assert isinstance(result, Requirements)
    assert result.area == "Bole"
    assert result.max_budget_etb == 8_000_000
    assert result.property_type == "apartment"
    assert result.bedrooms == 2
    assert result.listing_type == "sale"
    assert len(client.requests) == 1


def test_valid_clarification_is_returned():
    client = FakeLLMClient(
        [response(clarification_json("Are you looking to buy or rent?"))]
    )

    result = extract_requirements("I need an apartment in Bole.", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "Are you looking to buy or rent?"
    assert len(client.requests) == 1


def test_malformed_json_is_retried_once_then_succeeds():
    client = FakeLLMClient(
        [
            response("{not valid json"),
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    listing_type="rent",
                )
            ),
        ]
    )

    result = extract_requirements("I need a place in Bole.", client=client)

    assert isinstance(result, Requirements)
    assert result.area == "Bole"
    assert len(client.requests) == 2


def test_malformed_json_twice_raises_invalid_response_error():
    client = FakeLLMClient(
        [response("{not valid json"), response("{still not valid json")]
    )

    with pytest.raises(LLMInvalidResponseError):
        extract_requirements("I need a place in Bole.", client=client)

    assert len(client.requests) == 2


def test_timeout_is_retried_once_then_succeeds():
    client = FakeLLMClient(
        [
            LLMTimeoutError("provider timed out"),
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    listing_type="rent",
                )
            ),
        ]
    )

    result = extract_requirements("I need a place in Bole.", client=client)

    assert isinstance(result, Requirements)
    assert len(client.requests) == 2


def test_timeout_twice_propagates_timeout_error():
    client = FakeLLMClient(
        [LLMTimeoutError("provider timed out"), LLMTimeoutError("provider timed out")]
    )

    with pytest.raises(LLMTimeoutError, match="provider timed out"):
        extract_requirements("I need a place in Bole.", client=client)

    assert len(client.requests) == 2


def test_provider_error_is_retried_once_then_succeeds():
    client = FakeLLMClient(
        [
            LLMProviderError("provider unavailable"),
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    listing_type="rent",
                )
            ),
        ]
    )

    result = extract_requirements("I need a place in Bole.", client=client)

    assert isinstance(result, Requirements)
    assert len(client.requests) == 2


def test_provider_error_twice_propagates_provider_error():
    client = FakeLLMClient(
        [
            LLMProviderError("provider unavailable"),
            LLMProviderError("provider unavailable"),
        ]
    )

    with pytest.raises(LLMProviderError, match="provider unavailable"):
        extract_requirements("I need a place in Bole.", client=client)

    assert len(client.requests) == 2


def test_irrelevant_message_clarification_is_returned():
    client = FakeLLMClient(
        [
            response(
                clarification_json(
                    "Are you looking for a property to buy or rent?"
                )
            )
        ]
    )

    result = extract_requirements("What is the weather today?", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "Are you looking for a property to buy or rent?"
    assert result.question.count("?") == 1


def test_contextual_budget_clarification_is_canonicalized():
    client = FakeLLMClient(
        [
            response(
                clarification_json(
                    "What is your maximum budget in ETB for this purchase?"
                )
            )
        ]
    )

    result = extract_requirements("I want to buy a house in Bole.", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "What is your maximum budget in ETB?"


def test_amharic_budget_clarification_is_canonicalized_to_english():
    client = FakeLLMClient(
        [
            response(
                clarification_json(
                    "ለዚህ የኪራይ ቤት ዝግጅት ከፍተኛው በጀትዎ ምን ያህል ነው?"
                )
            )
        ]
    )

    result = extract_requirements("በቦሌ ቤት ኪራይ እፈልጋለሁ።", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "What is your maximum budget in ETB?"


def test_contextual_sale_rent_clarification_is_canonicalized():
    client = FakeLLMClient(
        [
            response(
                clarification_json(
                    "Would you like to buy or rent the apartment in Bole?"
                )
            )
        ]
    )

    result = extract_requirements("2-bedroom apartment in Bole.", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "Are you looking to buy or rent?"


def test_irrelevant_redirect_is_canonicalized():
    client = FakeLLMClient(
        [
            response(
                clarification_json(
                    "I am an assistant dedicated to property search in Addis Ababa. "
                    "How can I help you with buying or renting a property?"
                )
            )
        ]
    )

    result = extract_requirements("What is the weather today?", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "Are you looking for a property to buy or rent?"


def test_custom_clarification_wording_is_preserved():
    client = FakeLLMClient(
        [response(clarification_json("Which neighbourhood do you prefer?"))]
    )

    result = extract_requirements("I need a place.", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "Which neighbourhood do you prefer?"


def test_missing_listing_type_asks_buy_or_rent():
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    property_type="apartment",
                )
            )
        ]
    )

    result = extract_requirements("I need an apartment in Bole under 8M.", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "Are you looking to buy or rent?"
    assert result.question.count("?") == 1
    assert len(client.requests) == 1


def test_missing_budget_asks_for_maximum_budget():
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="Bole",
                    property_type="house",
                    listing_type="rent",
                )
            )
        ]
    )

    result = extract_requirements("I want to rent a house in Bole.", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "What is your maximum budget in ETB?"
    assert result.question.count("?") == 1
    assert len(client.requests) == 1


def test_both_missing_asks_listing_type_first():
    client = FakeLLMClient([response(requirements_json())])

    result = extract_requirements("I need an apartment in Bole.", client=client)

    assert isinstance(result, Clarification)
    assert result.question == "Are you looking to buy or rent?"
    assert result.question.count("?") == 1
    assert len(client.requests) == 1


def test_contradictory_budget_range_asks_one_targeted_question():
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="Bole",
                    min_budget_etb=10_000_000,
                    max_budget_etb=5_000_000,
                    listing_type="sale",
                )
            )
        ]
    )

    result = extract_requirements(
        "I want a house for sale in Bole between 10M and 5M.",
        client=client,
    )

    assert isinstance(result, Clarification)
    assert result.question == "Which budget range should I use?"
    assert result.question.count("?") == 1
    assert len(client.requests) == 1


def test_raw_area_is_preserved():
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="ቦሌ",
                    max_budget_etb=8_000_000,
                    listing_type="rent",
                )
            )
        ]
    )

    result = extract_requirements("በቦሌ ቤት ኪራይ እፈልጋለሁ።", client=client)

    assert isinstance(result, Requirements)
    assert result.area == "ቦሌ"


def test_history_is_passed_through():
    history = make_history()
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="Yeka",
                    max_budget_etb=25_000_000,
                    listing_type="sale",
                )
            )
        ]
    )

    extract_requirements("Continue my search.", history=history, client=client)

    assert client.requests[0].history == history


def test_invalid_structured_output_is_retried_once_then_succeeds():
    client = FakeLLMClient(
        [
            response(requirements_json(property_type="office")),
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    property_type="apartment",
                    listing_type="rent",
                )
            ),
        ]
    )

    result = extract_requirements("I need an apartment in Bole.", client=client)

    assert isinstance(result, Requirements)
    assert result.property_type == "apartment"
    assert len(client.requests) == 2


def test_invalid_structured_output_twice_raises():
    client = FakeLLMClient(
        [
            response(requirements_json(property_type="office")),
            response(requirements_json(property_type="office")),
        ]
    )

    with pytest.raises(LLMInvalidResponseError):
        extract_requirements("I need an apartment in Bole.", client=client)

    assert len(client.requests) == 2


def test_multi_question_clarification_is_retried_once_then_succeeds():
    client = FakeLLMClient(
        [
            response(
                clarification_json(
                    "Are you looking to buy or rent? What is your maximum budget?"
                )
            ),
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    listing_type="rent",
                )
            ),
        ]
    )

    result = extract_requirements("I need a place in Bole.", client=client)

    assert isinstance(result, Requirements)
    assert len(client.requests) == 2


def test_missing_property_type_is_not_asked_about():
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=40_000,
                    listing_type="rent",
                )
            )
        ]
    )

    result = extract_requirements("I want to rent a place in Bole under 40,000.", client=client)

    assert isinstance(result, Requirements)
    assert result.property_type is None
    assert len(client.requests) == 1


def test_request_contains_system_prompt_schema_and_empty_history():
    client = FakeLLMClient(
        [
            response(
                requirements_json(
                    area="Bole",
                    max_budget_etb=8_000_000,
                    listing_type="rent",
                )
            )
        ]
    )

    extract_requirements("I need a place in Bole.", client=client)

    request = client.requests[0]
    assert request.system_prompt
    assert "preserve" in request.system_prompt.lower()
    assert request.response_schema is not None
    assert request.history == []
