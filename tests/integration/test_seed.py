import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.engine import engine
from app.db.models import Area, AreaAlias, Property
from app.db.seed import (
    AREA_SEEDS,
    PROPERTY_SEEDS,
    SEED_CODE_PREFIX,
    seed_database,
)

SEED_PREFIX = SEED_CODE_PREFIX
EXPECTED_AREAS = 10
EXPECTED_ALIASES = 25
EXPECTED_PROPERTIES = 50


@pytest.fixture()
def session():
    database_session = Session(engine)
    try:
        yield database_session
    finally:
        # Tests must not leave seed rows in the development database.
        database_session.rollback()
        database_session.close()


def _seed_property_count(session: Session) -> int:
    return session.scalar(
        select(func.count())
        .select_from(Property)
        .where(Property.title.like(f"{SEED_PREFIX}%"))
    )


def _seed_counts(session: Session) -> tuple[int, int, int]:
    area_names = [area.name for area in AREA_SEEDS]
    aliases = [alias for area in AREA_SEEDS for alias in area.aliases]

    area_count = session.scalar(
        select(func.count()).select_from(Area).where(Area.name.in_(area_names))
    )
    alias_count = session.scalar(
        select(func.count()).select_from(AreaAlias).where(AreaAlias.alias.in_(aliases))
    )
    property_count = _seed_property_count(session)
    return area_count, alias_count, property_count


def test_seed_definitions_cover_the_required_mix():
    assert len(AREA_SEEDS) == EXPECTED_AREAS
    assert sum(len(area.aliases) for area in AREA_SEEDS) == EXPECTED_ALIASES
    assert len(PROPERTY_SEEDS) == EXPECTED_PROPERTIES

    assert len({item.code for item in PROPERTY_SEEDS}) == EXPECTED_PROPERTIES
    assert len({item.title for item in PROPERTY_SEEDS}) == EXPECTED_PROPERTIES

    area_names = {area.name for area in AREA_SEEDS}
    assert {item.area for item in PROPERTY_SEEDS} == area_names
    assert {item.listing_type for item in PROPERTY_SEEDS} == {"sale", "rent"}
    assert {item.property_type for item in PROPERTY_SEEDS} == {
        "apartment",
        "house",
        "land",
        "commercial",
    }

    # Prices are whole birr, never floats.
    assert all(
        type(item.price_etb) is int and item.price_etb > 0
        for item in PROPERTY_SEEDS
    )
    assert all(item.size_sqm > 0 for item in PROPERTY_SEEDS)

    for item in PROPERTY_SEEDS:
        if item.listing_type == "sale":
            assert item.price_period == "total"
            assert item.status in {"available", "reserved", "sold"}
        else:
            assert item.price_period in {"month", "year"}
            assert item.status in {"available", "reserved", "rented"}

        if item.property_type == "land":
            assert item.bedrooms is None
            assert item.bathrooms is None
        if item.bedrooms is not None:
            assert 0 <= item.bedrooms <= 10
        if item.bathrooms is not None:
            assert 0 <= item.bathrooms <= 20

        assert item.amenities is None or isinstance(item.amenities, tuple)

    canonical_names = {area.name.lower() for area in AREA_SEEDS}
    aliases = [alias for area in AREA_SEEDS for alias in area.aliases]
    assert len(aliases) == len(set(aliases))
    assert all(alias == alias.strip().lower() for alias in aliases)
    assert not (set(aliases) & canonical_names)


def test_seed_inserts_fifty_synthetic_properties_with_valid_foreign_keys(session):
    before = _seed_property_count(session)
    result = seed_database(session)

    assert _seed_property_count(session) == EXPECTED_PROPERTIES
    assert result.properties_created == EXPECTED_PROPERTIES - before

    rows = session.execute(
        select(Property, Area.name)
        .join(Area, Property.area_id == Area.id)
        .where(Property.title.like(f"{SEED_PREFIX}%"))
    ).all()

    assert len(rows) == EXPECTED_PROPERTIES
    assert len({property_row.title for property_row, _ in rows}) == EXPECTED_PROPERTIES
    assert all(property_row.is_synthetic is True for property_row, _ in rows)
    assert all(
        type(property_row.price_etb) is int and property_row.price_etb > 0
        for property_row, _ in rows
    )
    assert {area_name for _, area_name in rows} == {
        area.name for area in AREA_SEEDS
    }
    assert {property_row.listing_type for property_row, _ in rows} == {
        "sale",
        "rent",
    }
    assert {property_row.property_type for property_row, _ in rows} == {
        "apartment",
        "house",
        "land",
        "commercial",
    }

    land_rows = [
        property_row
        for property_row, _ in rows
        if property_row.property_type == "land"
    ]
    assert land_rows
    assert all(
        property_row.bedrooms is None and property_row.bathrooms is None
        for property_row in land_rows
    )

    # None means unknown (SQL NULL); [] means "no amenities".
    null_amenities = session.scalar(
        select(func.count())
        .select_from(Property)
        .where(
            Property.title.like(f"{SEED_PREFIX}%"),
            Property.amenities.is_(None),
        )
    )
    empty_amenities = session.scalar(
        select(func.count())
        .select_from(Property)
        .where(
            Property.title.like(f"{SEED_PREFIX}%"),
            Property.amenities == [],
        )
    )
    assert null_amenities == 2
    assert empty_amenities == 2


def test_seed_areas_and_aliases_are_linked_without_duplicates(session):
    seed_database(session)

    area_names = {area.name for area in AREA_SEEDS}
    areas = session.scalars(select(Area).where(Area.name.in_(area_names))).all()
    assert {area.name for area in areas} == area_names
    assert len(areas) == EXPECTED_AREAS

    expected_alias_map = {
        alias: area.name for area in AREA_SEEDS for alias in area.aliases
    }
    aliases = session.scalars(
        select(AreaAlias).where(AreaAlias.alias.in_(expected_alias_map))
    ).all()
    assert len(aliases) == EXPECTED_ALIASES
    assert len({alias.alias for alias in aliases}) == EXPECTED_ALIASES

    area_by_id = {
        area.id: area.name for area in session.scalars(select(Area)).all()
    }
    assert {
        alias.alias: area_by_id[alias.area_id] for alias in aliases
    } == expected_alias_map


def test_seed_is_idempotent(session):
    seed_database(session)
    before = _seed_counts(session)
    assert before == (EXPECTED_AREAS, EXPECTED_ALIASES, EXPECTED_PROPERTIES)

    second_result = seed_database(session)

    assert second_result.areas_created == 0
    assert second_result.aliases_created == 0
    assert second_result.properties_created == 0
    assert _seed_counts(session) == before
