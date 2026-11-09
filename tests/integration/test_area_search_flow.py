import json

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.engine import engine
from app.db.models import Area, Property
from app.db.search import (
    PropertySearchFilters,
    resolve_area,
    resolve_area_id,
    search_properties,
)
from app.llm.client import LLMResponse
from app.llm.fake import FakeLLMClient
from app.llm.requirements import Clarification, Requirements
from app.llm.search_flow import search_from_message


@pytest.fixture()
def session():
    with Session(engine) as database_session:
        yield database_session


def _area_id(session: Session, name: str) -> int:
    return session.scalar(select(Area.id).where(Area.name == name))


@pytest.mark.parametrize(
    ("raw_area", "canonical_name", "matched_alias"),
    [
        ("Bole", "Bole", None),
        ("  bOlE  ", "Bole", None),
        ("bole sub-city", "Bole", "bole sub-city"),
        ("ቦሌ", "Bole", "ቦሌ"),
        ("cherkos", "Kirkos", "cherkos"),
        ("ንፋስ ስልክ ላፍቶ", "Nifas Silk-Lafto", "ንፋስ ስልክ ላፍቶ"),
    ],
)
def test_resolve_area_uses_names_and_aliases(
    session, raw_area, canonical_name, matched_alias
):
    resolution = resolve_area(session, raw_area)

    assert resolution.raw == raw_area
    assert resolution.area_id == _area_id(session, canonical_name)
    assert resolution.canonical_name == canonical_name
    assert resolution.matched_alias == matched_alias
    assert resolve_area_id(session, raw_area) == resolution.area_id


def test_resolve_area_preserves_unknown_raw_text(session):
    resolution = resolve_area(session, "  Atlantis  ")

    assert resolution.raw == "  Atlantis  "
    assert resolution.area_id is None
    assert resolution.canonical_name is None
    assert resolution.matched_alias is None
    assert resolve_area_id(session, "Atlantis") is None


def test_property_search_maps_filters_to_database_rows(session):
    sample = session.scalar(
        select(Property)
        .where(
            Property.property_type.is_not(None),
            Property.bedrooms.is_not(None),
        )
        .order_by(Property.id)
        .limit(1)
    )
    assert sample is not None

    filters = PropertySearchFilters(
        listing_type=sample.listing_type,
        property_type=sample.property_type,
        area=sample.area.name,
        max_price=sample.price_etb,
        bedrooms=sample.bedrooms,
        limit=100,
    )
    result = search_properties(session, filters)

    expected_ids = list(
        session.scalars(
            select(Property.id)
            .where(
                Property.area_id == sample.area_id,
                Property.listing_type == sample.listing_type,
                Property.property_type == sample.property_type,
                Property.bedrooms == sample.bedrooms,
                Property.price_etb <= sample.price_etb,
            )
            .order_by(Property.id)
        ).all()
    )

    assert [row.id for row in result.properties] == expected_ids
    assert sample.id in expected_ids
    assert result.resolved_area is not None
    assert result.resolved_area.canonical_name == sample.area.name


def test_property_search_unknown_area_returns_no_rows(session):
    result = search_properties(
        session,
        PropertySearchFilters(area="Atlantis", listing_type="rent"),
    )

    assert result.properties == ()
    assert result.resolved_area is not None
    assert result.resolved_area.area_id is None


def test_search_flow_returns_clarification_without_touching_the_database():
    client = FakeLLMClient(
        [
            LLMResponse(
                content=json.dumps({"question": "Are you looking to buy or rent?"}),
                model="fake",
            )
        ]
    )

    result = search_from_message(
        "I need a 2-bedroom apartment in Bole.",
        client=client,
        session=None,  # A clarification must not run a query.
    )

    assert isinstance(result.requirements, Clarification)
    assert result.properties == ()
    assert result.resolved_area is None


def test_search_flow_preserves_raw_area_and_uses_database_rows(session):
    requirements = {
        "area": "ቦሌ",
        "min_budget_etb": None,
        "max_budget_etb": 60_000,
        "property_type": "apartment",
        "bedrooms": 2,
        "listing_type": "rent",
        "furnished": None,
    }
    client = FakeLLMClient(
        [LLMResponse(content=json.dumps(requirements), model="fake")]
    )

    result = search_from_message(
        "በቦሌ የሚገኝ ባለ 2 መኝታ አፓርታማ ኪራይ በ60,000 ብር እፈልጋለሁ።",
        client=client,
        session=session,
        limit=100,
    )

    assert isinstance(result.requirements, Requirements)
    assert result.requirements.area == "ቦሌ"
    assert result.resolved_area is not None
    assert result.resolved_area.raw == "ቦሌ"
    assert result.resolved_area.canonical_name == "Bole"
    assert result.resolved_area.matched_alias == "ቦሌ"

    expected_ids = list(
        session.scalars(
            select(Property.id)
            .join(Area, Property.area_id == Area.id)
            .where(
                func.lower(func.btrim(Area.name)) == "bole",
                Property.listing_type == "rent",
                Property.property_type == "apartment",
                Property.bedrooms == 2,
                Property.price_etb <= 60_000,
            )
            .order_by(Property.id)
        ).all()
    )

    assert expected_ids
    assert [row.id for row in result.properties] == expected_ids


def test_search_flow_unknown_area_returns_no_fabricated_rows(session):
    requirements = {
        "area": "Sarbet",
        "min_budget_etb": None,
        "max_budget_etb": 35_000,
        "property_type": "apartment",
        "bedrooms": 2,
        "listing_type": "rent",
        "furnished": None,
    }
    client = FakeLLMClient(
        [LLMResponse(content=json.dumps(requirements), model="fake")]
    )

    result = search_from_message(
        "2 br flat in Sarbet for rent, budget 35k",
        client=client,
        session=session,
    )

    assert isinstance(result.requirements, Requirements)
    assert result.requirements.area == "Sarbet"
    assert result.resolved_area is not None
    assert result.resolved_area.area_id is None
    assert result.properties == ()
