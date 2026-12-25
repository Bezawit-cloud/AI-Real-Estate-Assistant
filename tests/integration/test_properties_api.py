import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.db.engine import engine
from app.db.models import Area, Property
from app.main import app

client = TestClient(app)


@pytest.fixture()
def session():
    with Session(engine) as database_session:
        yield database_session


def _property_ids(session: Session, *conditions) -> list[int]:
    statement = select(Property.id).order_by(Property.id)
    if conditions:
        statement = statement.where(*conditions)
    return list(session.scalars(statement).all())


def _area_property_ids(session: Session, area_name: str) -> list[int]:
    normalized = area_name.strip().lower()
    return list(
        session.scalars(
            select(Property.id)
            .join(Area, Property.area_id == Area.id)
            .where(func.lower(func.btrim(Area.name)) == normalized)
            .order_by(Property.id)
        ).all()
    )


def _response_ids(response) -> list[int]:
    return [item["id"] for item in response.json()]


def test_list_returns_all_seeded_properties_in_id_order(session):
    expected_ids = _property_ids(session)

    response = client.get("/properties", params={"limit": 100})

    assert response.status_code == 200
    payload = response.json()
    assert _response_ids(response) == expected_ids
    assert all(item["is_synthetic"] is True for item in payload)

    first = payload[0]
    assert isinstance(first["price_etb"], int)
    assert first["area"]["name"]
    assert "area_id" not in first
    assert "description" in first


@pytest.mark.parametrize(
    ("params", "condition"),
    [
        ({"listing_type": "rent"}, Property.listing_type == "rent"),
        ({"property_type": "house"}, Property.property_type == "house"),
        ({"bedrooms": 2}, Property.bedrooms == 2),
        ({"furnished": "true"}, Property.furnished.is_(True)),
        ({"furnished": "false"}, Property.furnished.is_(False)),
        ({"status": "reserved"}, Property.status == "reserved"),
        ({"min_price": 10_000_000}, Property.price_etb >= 10_000_000),
        ({"max_price": 100_000}, Property.price_etb <= 100_000),
    ],
)
def test_each_simple_filter_matches_the_database(session, params, condition):
    expected_ids = _property_ids(session, condition)

    response = client.get("/properties", params={**params, "limit": 100})

    assert response.status_code == 200
    assert _response_ids(response) == expected_ids


def test_filter_by_canonical_area(session):
    expected_ids = _area_property_ids(session, "Bole")

    response = client.get("/properties", params={"area": "Bole", "limit": 100})

    assert response.status_code == 200
    assert _response_ids(response) == expected_ids


@pytest.mark.parametrize("alias", ["bole sub-city", "ቦሌ"])
def test_filter_by_area_alias(session, alias):
    expected_ids = _area_property_ids(session, "Bole")

    response = client.get("/properties", params={"area": alias, "limit": 100})

    assert response.status_code == 200
    assert _response_ids(response) == expected_ids


def test_area_lookup_is_case_insensitive_and_trimmed(session):
    expected_ids = _area_property_ids(session, "Bole")

    response = client.get(
        "/properties",
        params={"area": "  bOlE  ", "limit": 100},
    )

    assert response.status_code == 200
    assert _response_ids(response) == expected_ids


def test_unknown_area_returns_empty_list():
    response = client.get("/properties", params={"area": "Atlantis"})

    assert response.status_code == 200
    assert response.json() == []


def test_no_matching_properties_returns_empty_list():
    response = client.get(
        "/properties",
        params={"min_price": 999_999_999_999},
    )

    assert response.status_code == 200
    assert response.json() == []


def test_combine_multiple_filters(session):
    conditions = (
        Property.listing_type == "rent",
        Property.property_type == "apartment",
        Property.bedrooms == 1,
        Property.price_etb <= 50_000,
        Property.status == "available",
    )
    expected_ids = _property_ids(session, *conditions)
    assert expected_ids

    response = client.get(
        "/properties",
        params={
            "listing_type": "rent",
            "property_type": "apartment",
            "bedrooms": 1,
            "max_price": 50_000,
            "status": "available",
            "limit": 100,
        },
    )

    assert response.status_code == 200
    assert _response_ids(response) == expected_ids


def test_pagination_uses_limit_and_offset(session):
    all_ids = _property_ids(session)

    response = client.get("/properties", params={"limit": 7, "offset": 7})

    assert response.status_code == 200
    assert _response_ids(response) == all_ids[7:14]


def test_default_limit_is_twenty(session):
    all_ids = _property_ids(session)

    response = client.get("/properties")

    assert response.status_code == 200
    assert _response_ids(response) == all_ids[:20]


def test_maximum_limit_is_one_hundred(session):
    all_ids = _property_ids(session)

    response = client.get("/properties", params={"limit": 100})

    assert response.status_code == 200
    assert _response_ids(response) == all_ids[:100]


def test_max_price_is_inclusive(session):
    property_row = session.scalar(
        select(Property).order_by(Property.price_etb, Property.id).limit(1)
    )

    response = client.get(
        "/properties",
        params={"max_price": property_row.price_etb, "limit": 100},
    )

    assert response.status_code == 200
    assert property_row.id in _response_ids(response)


def test_min_price_is_inclusive(session):
    property_row = session.scalar(
        select(Property).order_by(Property.price_etb.desc(), Property.id).limit(1)
    )

    response = client.get(
        "/properties",
        params={"min_price": property_row.price_etb, "limit": 100},
    )

    assert response.status_code == 200
    assert property_row.id in _response_ids(response)


@pytest.mark.parametrize(
    "params",
    [
        {"listing_type": "lease"},
        {"property_type": "office"},
        {"status": "pending"},
    ],
)
def test_invalid_enum_values_return_422(params):
    response = client.get("/properties", params=params)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"min_price": -1},
        {"max_price": -1},
        {"min_price": 100, "max_price": 50},
    ],
)
def test_invalid_prices_return_422(params):
    response = client.get("/properties", params=params)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"limit": 0},
        {"limit": -1},
        {"limit": 101},
    ],
)
def test_invalid_pagination_returns_422(params):
    response = client.get("/properties", params=params)

    assert response.status_code == 422


def test_get_existing_property(session):
    property_row = session.scalar(
        select(Property)
        .options(joinedload(Property.area))
        .order_by(Property.id)
        .limit(1)
    )

    response = client.get(f"/properties/{property_row.id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == property_row.id
    assert payload["title"] == property_row.title
    assert payload["price_etb"] == property_row.price_etb
    assert payload["area"] == {
        "id": property_row.area.id,
        "name": property_row.area.name,
    }
    assert payload["amenities"] == property_row.amenities


def test_get_nonexistent_property_returns_404(session):
    missing_id = session.scalar(select(func.max(Property.id))) + 1

    response = client.get(f"/properties/{missing_id}")

    assert response.status_code == 404
    assert "detail" in response.json()


@pytest.mark.parametrize("property_id", ["not-an-int", "0", "-1"])
def test_invalid_property_id_returns_422(property_id):
    response = client.get(f"/properties/{property_id}")

    assert response.status_code == 422


def test_amenities_preserve_null_and_empty_array(session):
    null_property = session.scalar(
        select(Property)
        .where(Property.amenities.is_(None))
        .order_by(Property.id)
        .limit(1)
    )
    empty_property = session.scalar(
        select(Property)
        .where(Property.amenities == [])
        .order_by(Property.id)
        .limit(1)
    )

    assert null_property is not None
    assert empty_property is not None

    null_response = client.get(f"/properties/{null_property.id}")
    empty_response = client.get(f"/properties/{empty_property.id}")

    assert null_response.status_code == 200
    assert empty_response.status_code == 200
    assert null_response.json()["amenities"] is None
    assert empty_response.json()["amenities"] == []
