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
        limit=5,
    )

    assert arguments.listing_type == "rent"
    assert arguments.property_type == "apartment"
    assert arguments.area == "Bole"
    assert arguments.min_budget_etb == 30_000
    assert arguments.max_budget_etb == 50_000
    assert arguments.bedrooms == 2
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
