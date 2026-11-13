from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Numeric,
    SmallInteger,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import configure_mappers

from app.db.models import Base


def test_models_register_core_and_action_tables():
    assert set(Base.metadata.tables) == {
        "areas",
        "area_aliases",
        "properties",
        "consent_records",
        "leads",
        "viewing_requests",
        "handoffs",
        "conversations",
        "conversation_messages",
        "turn_traces",
    }


def test_primary_keys_are_bigint_identity():
    for table in Base.metadata.tables.values():
        if table.name == "conversations":
            assert isinstance(table.c.id.type, Text)
            assert table.c.id.primary_key
            continue

        id_column = table.c.id
        assert isinstance(id_column.type, BigInteger)
        assert id_column.primary_key
        assert id_column.identity is not None


def test_property_column_types_and_nullability():
    properties = Base.metadata.tables["properties"]

    assert isinstance(properties.c.price_etb.type, BigInteger)
    assert properties.c.price_etb.nullable is False
    assert isinstance(properties.c.size_sqm.type, Numeric)
    assert isinstance(properties.c.amenities.type, JSONB)
    assert properties.c.amenities.type.none_as_null is True
    assert properties.c.amenities.nullable is True
    assert isinstance(properties.c.bedrooms.type, SmallInteger)
    assert isinstance(properties.c.bathrooms.type, SmallInteger)
    assert properties.c.property_type.nullable is True
    assert properties.c.is_synthetic.nullable is False
    assert properties.c.is_synthetic.default is None
    assert properties.c.is_synthetic.server_default is None
    assert properties.c.created_at.type.timezone is True
    assert properties.c.updated_at.type.timezone is True
    assert properties.c.updated_at.onupdate is not None
    assert properties.c.status.server_default is not None

    aliases = Base.metadata.tables["area_aliases"]
    assert aliases.c.alias.nullable is False
    assert aliases.c.area_id.nullable is False


def test_foreign_keys_and_delete_actions():
    areas = Base.metadata.tables["areas"]
    aliases = Base.metadata.tables["area_aliases"]
    properties = Base.metadata.tables["properties"]

    parent_fk = next(iter(areas.c.parent_area_id.foreign_keys))
    assert parent_fk.target_fullname == "areas.id"
    assert parent_fk.ondelete == "RESTRICT"

    alias_fk = next(iter(aliases.c.area_id.foreign_keys))
    assert alias_fk.target_fullname == "areas.id"
    assert alias_fk.ondelete == "CASCADE"

    property_fk = next(iter(properties.c.area_id.foreign_keys))
    assert property_fk.target_fullname == "areas.id"
    assert property_fk.ondelete == "RESTRICT"


def test_indexes_support_search_and_area_lookup():
    properties = Base.metadata.tables["properties"]
    property_indexes = {index.name: index for index in properties.indexes}

    composite = property_indexes["ix_properties_area_listing_status_price"]
    assert [column.name for column in composite.columns] == [
        "area_id",
        "listing_type",
        "status",
        "price_etb",
    ]
    bedrooms = property_indexes["ix_properties_bedrooms"]
    assert [column.name for column in bedrooms.columns] == ["bedrooms"]

    areas = Base.metadata.tables["areas"]
    area_indexes = {index.name: index for index in areas.indexes}
    name_index = area_indexes["uq_areas_name_lower"]
    assert name_index.unique is True
    assert "lower" in str(name_index.expressions[0]).lower()

    aliases = Base.metadata.tables["area_aliases"]
    alias_indexes = {index.name: index for index in aliases.indexes}
    assert [column.name for column in alias_indexes["ix_area_aliases_area_id"].columns] == [
        "area_id"
    ]


def test_unique_alias_constraint():
    aliases = Base.metadata.tables["area_aliases"]
    unique_constraints = [
        constraint
        for constraint in aliases.constraints
        if isinstance(constraint, UniqueConstraint)
    ]
    assert any(
        [column.name for column in constraint.columns] == ["alias"]
        for constraint in unique_constraints
    )


def test_check_constraints_cover_approved_rules():
    properties = Base.metadata.tables["properties"]
    checks = {
        constraint.name: str(constraint.sqltext)
        for constraint in properties.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert "price_etb > 0" in checks["ck_properties_price_positive"]
    assert "property_type" in checks["ck_properties_property_type_valid"]
    assert "IS NULL" in checks["ck_properties_property_type_valid"]
    assert "'land'" in checks["ck_properties_land_has_no_rooms"]
    assert "bedrooms" in checks["ck_properties_bedrooms_range"]
    assert "bathrooms" in checks["ck_properties_bathrooms_range"]
    assert "jsonb_typeof" in checks["ck_properties_amenities_array"]
    assert "price_period" in checks["ck_properties_price_period_matches_listing_type"]
    assert "status" in checks["ck_properties_status_matches_listing_type"]

    areas = Base.metadata.tables["areas"]
    area_checks = {
        constraint.name: str(constraint.sqltext)
        for constraint in areas.constraints
        if isinstance(constraint, CheckConstraint)
    }
    assert "length(btrim(name))" in area_checks["ck_areas_name_not_blank"]
    assert "parent_area_id" in area_checks["ck_areas_parent_not_self"]

    aliases = Base.metadata.tables["area_aliases"]
    alias_checks = {
        constraint.name: str(constraint.sqltext)
        for constraint in aliases.constraints
        if isinstance(constraint, CheckConstraint)
    }
    assert "lower(btrim(alias))" in alias_checks["ck_area_aliases_alias_normalized"]


def test_relationships_configure_without_errors():
    configure_mappers()
