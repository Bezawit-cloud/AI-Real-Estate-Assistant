import json
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.agent.real_estate_tools import (
    GET_PROPERTY_DETAILS_TOOL,
    SEARCH_PROPERTIES_TOOL,
    GetPropertyDetailsArgs,
    SearchPropertiesArgs,
    _property_details,
    _property_summary,
    build_property_tool_registry,
    build_property_tools,
)
from app.agent.tools import ToolRegistry
from app.llm.client import ToolCall


def test_search_arguments_default_to_no_filters_and_twenty_results():
    arguments = SearchPropertiesArgs()

    assert arguments.listing_type is None
    assert arguments.property_type is None
    assert arguments.area is None
    assert arguments.min_budget_etb is None
    assert arguments.max_budget_etb is None
    assert arguments.bedrooms is None
    assert arguments.limit == 20


def test_search_arguments_accept_all_supported_filters():
    arguments = SearchPropertiesArgs(
        listing_type="rent",
        property_type="apartment",
        area="Bole",
        min_budget_etb=30_000,
        max_budget_etb=50_000,
        bedrooms=2,
        furnished=True,
        limit=5,
    )

    assert arguments.listing_type == "rent"
    assert arguments.property_type == "apartment"
    assert arguments.area == "Bole"
    assert arguments.min_budget_etb == 30_000
    assert arguments.max_budget_etb == 50_000
    assert arguments.bedrooms == 2
    assert arguments.furnished is True
    assert arguments.limit == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_budget_etb": 100, "max_budget_etb": 50},
        {"min_budget_etb": 0},
        {"max_budget_etb": -1},
        {"min_budget_etb": 100.0},
        {"min_budget_etb": "100"},
        {"bedrooms": -1},
        {"bedrooms": 11},
        {"limit": 0},
        {"limit": 101},
        {"listing_type": "lease"},
        {"property_type": "office"},
        {"area": ""},
        {"unexpected": True},
    ],
)
def test_invalid_search_arguments_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        SearchPropertiesArgs(**kwargs)


def test_property_details_arguments_require_positive_integer():
    arguments = GetPropertyDetailsArgs(property_id=7)

    assert arguments.property_id == 7

    for invalid_id in (0, -1, "7", 1.0):
        with pytest.raises(ValidationError):
            GetPropertyDetailsArgs(property_id=invalid_id)


def test_property_details_arguments_reject_unknown_fields():
    with pytest.raises(ValidationError):
        GetPropertyDetailsArgs(property_id=7, unexpected=True)


def sample_property():
    return SimpleNamespace(
        id=7,
        title="2-bedroom apartment with balcony",
        listing_type="rent",
        property_type="apartment",
        area=SimpleNamespace(id=3, name="Bole"),
        address_text="Bole Atlas",
        price_etb=55_000,
        price_period="month",
        bedrooms=2,
        bathrooms=2,
        size_sqm=Decimal("95.50"),
        furnished=True,
        amenities=["gym", "parking"],
        description="Bright apartment.",
        status="available",
        is_synthetic=True,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )


def test_property_summary_is_compact_and_json_safe():
    summary = _property_summary(sample_property())

    assert summary["id"] == 7
    assert summary["area"] == {"id": 3, "name": "Bole"}
    assert summary["size_sqm"] == 95.5
    assert "created_at" not in summary
    assert "description" not in summary
    json.dumps(summary)


def test_property_details_are_json_safe():
    details = _property_details(sample_property())

    assert details["id"] == 7
    assert details["size_sqm"] == 95.5
    assert details["amenities"] == ["gym", "parking"]
    assert details["created_at"] == "2026-01-01T00:00:00+00:00"
    assert details["updated_at"] == "2026-01-02T00:00:00+00:00"
    json.dumps(details)


def test_property_tool_registry_exposes_only_the_two_definitions():
    registry = build_property_tool_registry(session_factory=lambda: None)

    definitions = {definition.name: definition for definition in registry.definitions()}

    assert set(definitions) == {SEARCH_PROPERTIES_TOOL, GET_PROPERTY_DETAILS_TOOL}
    assert "limit" in definitions[SEARCH_PROPERTIES_TOOL].parameters_json_schema[
        "properties"
    ]
    assert (
        "property_id"
        in definitions[GET_PROPERTY_DETAILS_TOOL].parameters_json_schema["properties"]
    )


def test_registered_tool_can_be_unauthorized_by_a_custom_registry():
    tools = build_property_tools(session_factory=lambda: None)
    registry = ToolRegistry(allowed_tools={SEARCH_PROPERTIES_TOOL})
    for tool in tools:
        registry.register(tool)

    assert [definition.name for definition in registry.definitions()] == [
        SEARCH_PROPERTIES_TOOL
    ]

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=GET_PROPERTY_DETAILS_TOOL,
            arguments={"property_id": 1},
        )
    )

    assert result.result["error"]["code"] == "permission_denied"


def test_invalid_arguments_do_not_open_a_database_session():
    registry = build_property_tool_registry(session_factory=lambda: None)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SEARCH_PROPERTIES_TOOL,
            arguments={"min_budget_etb": 100, "max_budget_etb": 50},
        )
    )

    assert result.result["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("arguments", [{}, {"property_id": 0}, {"property_id": -1}])
def test_invalid_property_ids_are_rejected_before_opening_a_session(arguments):
    registry = build_property_tool_registry(session_factory=lambda: None)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=GET_PROPERTY_DETAILS_TOOL,
            arguments=arguments,
        )
    )

    assert result.result["error"]["code"] == "invalid_arguments"


def test_structured_search_payload_exposes_explicit_outcome_metadata():
    from app.agent.real_estate_tools import _search_payload
    from app.db.search import PropertySearchResult
    from app.retrieval.contracts import (
        INSUFFICIENT_EVIDENCE,
        MATCH,
        NO_MATCH,
    )

    insufficient = PropertySearchResult(
        properties=(),
        resolved_area=None,
        match_status=INSUFFICIENT_EVIDENCE,
        no_match_reason="no_structured_criteria",
        message="No structured search criteria were supplied.",
        applied_filters={},
    )
    payload = _search_payload(insufficient, 20)

    assert payload["match_status"] == INSUFFICIENT_EVIDENCE
    assert payload["no_match_reason"] == "no_structured_criteria"
    assert payload["message"] == "No structured search criteria were supplied."
    assert payload["applied_filters"] == {}
    assert payload["count"] == 0
    assert payload["properties"] == []
    assert payload["alternatives"] == []

    matched = PropertySearchResult(
        properties=(sample_property(),),
        resolved_area=None,
        match_status=MATCH,
    )
    matched_payload = _search_payload(matched, 20)
    assert matched_payload["match_status"] == MATCH
    assert matched_payload["count"] == 1
    assert matched_payload["properties"][0]["id"] == 7

    no_match = PropertySearchResult(
        properties=(),
        resolved_area=None,
        match_status=NO_MATCH,
        no_match_reason="strict_filters_no_match",
        message="No listings match all requested criteria.",
        applied_filters={"area": "Bole"},
    )
    no_match_payload = _search_payload(no_match, 20)
    assert no_match_payload["match_status"] == NO_MATCH
    assert no_match_payload["count"] == 0
    assert no_match_payload["properties"] == []


def test_search_payload_keeps_alternatives_separate_from_matches_and_count():
    from app.agent.real_estate_tools import _search_payload
    from app.db.search import PropertyAlternative, PropertySearchResult
    from app.retrieval.contracts import NO_MATCH

    alternative = PropertyAlternative(
        property=sample_property(),
        relaxed_filter="max_price",
        unmet_requirements=("max_price",),
        explanation=(
            "Alternative — does not satisfy max_price: listing price is "
            "55000 ETB, above the requested maximum of 50000 ETB."
        ),
    )
    result = PropertySearchResult(
        properties=(),
        resolved_area=None,
        match_status=NO_MATCH,
        no_match_reason="strict_filters_no_match",
        message="No listings match all requested criteria.",
        applied_filters={"max_price": 50000},
        alternatives=(alternative,),
    )

    payload = _search_payload(result, 20)

    assert payload["match_status"] == NO_MATCH
    assert payload["properties"] == []
    assert payload["count"] == 0
    assert len(payload["alternatives"]) == 1
    alternative_payload = payload["alternatives"][0]
    assert alternative_payload["is_match"] is False
    assert alternative_payload["relaxed_filter"] == "max_price"
    assert alternative_payload["unmet_requirements"] == ["max_price"]
    assert alternative_payload["property"]["id"] == 7
    json.dumps(payload)


def test_unfiltered_agent_search_returns_insufficient_evidence_without_rows():
    from app.db.search import PropertySearchFilters, search_properties
    from app.retrieval.contracts import INSUFFICIENT_EVIDENCE

    result = search_properties(
        object(),
        PropertySearchFilters(limit=5),
        require_criteria=True,
        include_alternatives=True,
    )

    assert result.match_status == INSUFFICIENT_EVIDENCE
    assert result.no_match_reason == "no_structured_criteria"
    assert result.properties == ()
    assert result.alternatives == ()
    assert result.message
