import json

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agent.real_estate_tools import (
    GET_PROPERTY_DETAILS_TOOL,
    SEARCH_PROPERTIES_TOOL,
    build_property_tool_registry,
)
from app.db.engine import engine
from app.db.models import Area, Property
from app.llm.client import ToolCall


@pytest.fixture()
def session():
    with Session(engine) as database_session:
        yield database_session


def session_factory():
    return Session(engine)


def test_search_tool_returns_database_backed_summaries(session):
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SEARCH_PROPERTIES_TOOL,
            arguments={
                "listing_type": "rent",
                "property_type": "apartment",
                "area": "ቦሌ",
                "max_budget_etb": 60_000,
                "bedrooms": 2,
                "limit": 10,
            },
        )
    )

    assert result.result["status"] == "ok"
    data = result.result["data"]
    assert data["resolved_area"] == {
        "raw": "ቦሌ",
        "area_id": session.scalar(select(Area.id).where(Area.name == "Bole")),
        "canonical_name": "Bole",
        "matched_alias": "ቦሌ",
    }
    assert data["count"] >= 1
    assert data["limit"] == 10
    assert all(item["price_etb"] <= 60_000 for item in data["properties"])
    assert all(item["listing_type"] == "rent" for item in data["properties"])
    assert all(item["property_type"] == "apartment" for item in data["properties"])
    assert all(item["bedrooms"] == 2 for item in data["properties"])
    assert all(item["area"]["name"] == "Bole" for item in data["properties"])
    json.dumps(result.result)


def test_search_tool_requires_structured_criteria():
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SEARCH_PROPERTIES_TOOL,
            arguments={"limit": 5},
        )
    )

    assert result.result["status"] == "ok"
    data = result.result["data"]
    assert data["match_status"] == "insufficient_evidence"
    assert data["no_match_reason"] == "no_structured_criteria"
    assert data["applied_filters"] == {}
    assert data["count"] == 0
    assert data["limit"] == 5
    assert data["resolved_area"] is None
    assert data["properties"] == []
    assert data["alternatives"] == []
    json.dumps(result.result)


def test_search_tool_supports_a_single_filter_and_limit():
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SEARCH_PROPERTIES_TOOL,
            arguments={"listing_type": "rent", "limit": 5},
        )
    )

    data = result.result["data"]
    assert data["match_status"] == "match"
    assert data["count"] == 5
    assert data["limit"] == 5
    assert data["resolved_area"] is None
    assert len(data["properties"]) == 5
    assert all(
        item["listing_type"] == "rent" for item in data["properties"]
    )
    json.dumps(result.result)


def test_search_tool_returns_empty_results_for_unknown_area():
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SEARCH_PROPERTIES_TOOL,
            arguments={"area": "Atlantis", "limit": 10},
        )
    )

    data = result.result["data"]
    assert data["count"] == 0
    assert data["properties"] == []
    assert data["resolved_area"]["area_id"] is None


def test_search_tool_applies_the_requested_limit():
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SEARCH_PROPERTIES_TOOL,
            arguments={"listing_type": "rent", "limit": 1},
        )
    )

    data = result.result["data"]
    assert data["match_status"] == "match"
    assert data["count"] == 1
    assert data["limit"] == 1
    assert len(data["properties"]) == 1


def test_get_property_details_returns_json_safe_details(session):
    property_id = session.scalar(select(func.min(Property.id)))
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=GET_PROPERTY_DETAILS_TOOL,
            arguments={"property_id": property_id},
        )
    )

    data = result.result["data"]
    assert data["found"] is True
    details = data["property"]
    assert details["id"] == property_id
    assert details["area"]["name"]
    assert isinstance(details["price_etb"], int)
    assert details["size_sqm"] is None or isinstance(details["size_sqm"], float)
    assert isinstance(details["created_at"], str)
    assert isinstance(details["updated_at"], str)
    assert isinstance(details["amenities"], list) or details["amenities"] is None
    json.dumps(result.result)


def test_get_property_details_returns_safe_not_found(session):
    missing_id = session.scalar(select(func.max(Property.id))) + 1
    registry = build_property_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=GET_PROPERTY_DETAILS_TOOL,
            arguments={"property_id": missing_id},
        )
    )

    assert result.result == {
        "status": "ok",
        "data": {
            "found": False,
            "property_id": missing_id,
        },
    }


class TrackingSession(Session):
    closed = False

    def close(self):
        self.closed = True
        super().close()


def test_tool_uses_and_closes_the_supplied_session():
    sessions = []

    def tracking_factory():
        database_session = TrackingSession(bind=engine)
        sessions.append(database_session)
        return database_session

    registry = build_property_tool_registry(session_factory=tracking_factory)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SEARCH_PROPERTIES_TOOL,
            arguments={"limit": 1},
        )
    )

    assert result.result["status"] == "ok"
    assert len(sessions) == 1
    assert sessions[0].closed is True
