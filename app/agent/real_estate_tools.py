"""Real estate tools backed by the existing PostgreSQL search layer."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session

from app.agent.tools import RegisteredTool, ToolContext, ToolRegistry
from app.db.models import Property
from app.db.search import (
    AreaResolution,
    PropertySearchFilters,
    PropertySearchResult,
    get_property_by_id,
    search_properties,
)
from app.llm.requirements import ListingType, PropertyType
from app.retrieval.contracts import MATCH

SessionFactory = Callable[[], Session]

SEARCH_PROPERTIES_TOOL = "search_properties"
GET_PROPERTY_DETAILS_TOOL = "get_property_details"
PROPERTY_TOOL_NAMES = frozenset(
    {SEARCH_PROPERTIES_TOOL, GET_PROPERTY_DETAILS_TOOL}
)


class SearchPropertiesArgs(BaseModel):
    """Customer-facing filters for a property search."""

    model_config = ConfigDict(extra="forbid")

    listing_type: ListingType | None = None
    property_type: PropertyType | None = None
    area: str | None = Field(default=None, min_length=1, max_length=200)
    min_budget_etb: int | None = Field(default=None, gt=0, strict=True)
    max_budget_etb: int | None = Field(default=None, gt=0, strict=True)
    bedrooms: int | None = Field(default=None, ge=0, le=10)
    furnished: bool | None = None
    limit: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def _budget_range_is_ordered(self) -> "SearchPropertiesArgs":
        if (
            self.min_budget_etb is not None
            and self.max_budget_etb is not None
            and self.min_budget_etb > self.max_budget_etb
        ):
            raise ValueError(
                "min_budget_etb must be less than or equal to max_budget_etb"
            )
        return self


class GetPropertyDetailsArgs(BaseModel):
    """Arguments for retrieving one property by its database ID."""

    model_config = ConfigDict(extra="forbid")

    property_id: int = Field(gt=0, strict=True)


def build_property_tools(
    *,
    session_factory: SessionFactory | None = None,
) -> list[RegisteredTool]:
    """Build the two property tools using a caller-supplied session factory."""
    factory = _resolve_session_factory(session_factory)
    return [
        RegisteredTool(
            name=SEARCH_PROPERTIES_TOOL,
            description=(
                "Search the property inventory using exact listing type, "
                "property type, area, budget, bedroom, and furnished filters. "
                "Returns compact matching property summaries plus an explicit "
                "match_status. When no structured criteria are supplied it "
                "returns insufficient_evidence instead of arbitrary rows; "
                "alternatives are separate and are never matches."
            ),
            arguments_model=SearchPropertiesArgs,
            handler=_make_search_handler(factory),
        ),
        RegisteredTool(
            name=GET_PROPERTY_DETAILS_TOOL,
            description=(
                "Get full details for one property by its numeric ID."
            ),
            arguments_model=GetPropertyDetailsArgs,
            handler=_make_details_handler(factory),
        ),
    ]


def build_property_tool_registry(
    *,
    session_factory: SessionFactory | None = None,
) -> ToolRegistry:
    """Create a registry that permits only the two property tools."""
    registry = ToolRegistry(allowed_tools=PROPERTY_TOOL_NAMES)
    for tool in build_property_tools(session_factory=session_factory):
        registry.register(tool)
    return registry


def _resolve_session_factory(
    session_factory: SessionFactory | None,
) -> SessionFactory:
    if session_factory is not None:
        return session_factory

    # Imported lazily so unit tests can import the argument models and
    # serializers without requiring database configuration.
    from app.db.session import SessionLocal

    return SessionLocal


def _make_search_handler(session_factory: SessionFactory):
    def handler(
        arguments: SearchPropertiesArgs,
        context: ToolContext,
    ) -> dict[str, Any]:
        preferences = context.preferences
        if preferences is not None:
            # Runtime-supplied preferences are trusted backend state and are
            # authoritative for every preference field, including cleared
            # fields represented as None. The model may only choose the limit.
            filters = PropertySearchFilters(
                listing_type=preferences.listing_type,
                property_type=preferences.property_type,
                area=preferences.area,
                min_price=preferences.min_budget_etb,
                max_price=preferences.max_budget_etb,
                bedrooms=preferences.bedrooms,
                furnished=preferences.furnished,
                limit=arguments.limit,
            )
        else:
            filters = PropertySearchFilters(
                listing_type=arguments.listing_type,
                property_type=arguments.property_type,
                area=arguments.area,
                min_price=arguments.min_budget_etb,
                max_price=arguments.max_budget_etb,
                bedrooms=arguments.bedrooms,
                furnished=arguments.furnished,
                limit=arguments.limit,
            )
        with session_factory() as session:
            result = search_properties(
                session,
                filters,
                require_criteria=True,
                include_alternatives=True,
            )
            return _search_payload(result, arguments.limit)

    return handler


def _make_details_handler(session_factory: SessionFactory):
    def handler(
        arguments: GetPropertyDetailsArgs,
        context: ToolContext,
    ) -> dict[str, Any]:
        with session_factory() as session:
            property_row = get_property_by_id(session, arguments.property_id)
            if property_row is None:
                return {
                    "found": False,
                    "property_id": arguments.property_id,
                }
            return {
                "found": True,
                "property": _property_details(property_row),
            }

    return handler


def _search_payload(
    result: PropertySearchResult,
    limit: int,
) -> dict[str, Any]:
    is_match = result.match_status == MATCH
    properties = (
        [_property_summary(property_row) for property_row in result.properties]
        if is_match
        else []
    )
    return {
        "match_status": result.match_status,
        "no_match_reason": result.no_match_reason,
        "message": result.message,
        "applied_filters": dict(result.applied_filters),
        "count": len(properties),
        "limit": limit,
        "resolved_area": _area_payload(result.resolved_area),
        "properties": properties,
        "alternatives": [
            {
                "is_match": False,
                "relaxed_filter": alternative.relaxed_filter,
                "unmet_requirements": list(alternative.unmet_requirements),
                "explanation": alternative.explanation,
                "property": _property_summary(alternative.property),
            }
            for alternative in result.alternatives
        ],
    }


def _area_payload(resolution: AreaResolution | None) -> dict[str, Any] | None:
    if resolution is None:
        return None
    return {
        "raw": resolution.raw,
        "area_id": resolution.area_id,
        "canonical_name": resolution.canonical_name,
        "matched_alias": resolution.matched_alias,
    }


def _property_summary(property_row: Property) -> dict[str, Any]:
    return _json_safe(
        {
            "id": property_row.id,
            "title": property_row.title,
            "listing_type": property_row.listing_type,
            "property_type": property_row.property_type,
            "area": {
                "id": property_row.area.id,
                "name": property_row.area.name,
            },
            "price_etb": property_row.price_etb,
            "price_period": property_row.price_period,
            "bedrooms": property_row.bedrooms,
            "bathrooms": property_row.bathrooms,
            "size_sqm": property_row.size_sqm,
            "furnished": property_row.furnished,
            "status": property_row.status,
        }
    )


def _property_details(property_row: Property) -> dict[str, Any]:
    details = _property_summary(property_row)
    details.update(
        {
            "address_text": property_row.address_text,
            "amenities": property_row.amenities,
            "description": property_row.description,
            "is_synthetic": property_row.is_synthetic,
            "created_at": property_row.created_at,
            "updated_at": property_row.updated_at,
        }
    )
    return _json_safe(details)


def _json_safe(value: Any) -> Any:
    """Recursively convert Decimal/date-like values to JSON-native values."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    return value
