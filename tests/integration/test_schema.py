from sqlalchemy import inspect, text

from app.db.engine import engine


def test_three_domain_tables_exist():
    tables = set(inspect(engine).get_table_names())
    assert {"areas", "area_aliases", "properties"} <= tables
    assert tables - {"alembic_version"} == {"areas", "area_aliases", "properties"}


def test_property_column_types_and_nullability():
    columns = {
        column["name"]: column
        for column in inspect(engine).get_columns("properties")
    }

    assert "BIGINT" in str(columns["price_etb"]["type"]).upper()
    assert columns["price_etb"]["nullable"] is False
    assert "NUMERIC" in str(columns["size_sqm"]["type"]).upper()
    assert "JSONB" in str(columns["amenities"]["type"]).upper()
    assert "SMALLINT" in str(columns["bedrooms"]["type"]).upper()
    assert columns["property_type"]["nullable"] is True
    assert columns["is_synthetic"]["nullable"] is False
    assert columns["is_synthetic"]["default"] is None
    assert columns["created_at"]["type"].timezone is True
    assert columns["updated_at"]["type"].timezone is True


def test_foreign_keys_and_delete_rules():
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                """
                SELECT conrelid::regclass::text, conname, confdeltype
                FROM pg_constraint
                WHERE contype = 'f'
                  AND conrelid::regclass::text IN
                      ('areas', 'area_aliases', 'properties')
                ORDER BY conrelid::regclass::text
                """
            )
        ).all()

    foreign_keys = {
        (table, name): delete_type for table, name, delete_type in rows
    }
    assert foreign_keys[("areas", "fk_areas_parent_area_id_areas")] == "r"
    assert foreign_keys[("area_aliases", "fk_area_aliases_area_id_areas")] == "c"
    assert foreign_keys[("properties", "fk_properties_area_id_areas")] == "r"


def test_check_constraints_exist_in_postgresql():
    with engine.connect() as connection:
        rows = connection.execute(
            text(
                """
                SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid)
                FROM pg_constraint
                WHERE contype = 'c'
                  AND conrelid::regclass::text IN
                      ('areas', 'area_aliases', 'properties')
                """
            )
        ).all()

    checks = {(table, name): definition for table, name, definition in rows}

    assert "price_etb > 0" in checks[("properties", "ck_properties_price_positive")]
    assert "IS NULL" in checks[("properties", "ck_properties_property_type_valid")]
    assert "'land'" in checks[("properties", "ck_properties_land_has_no_rooms")]
    assert "jsonb_typeof" in checks[("properties", "ck_properties_amenities_array")]
    assert "price_period" in checks[
        ("properties", "ck_properties_price_period_matches_listing_type")
    ]
    assert "status" in checks[
        ("properties", "ck_properties_status_matches_listing_type")
    ]
    assert "length(btrim(name))" in checks[("areas", "ck_areas_name_not_blank")]
    assert "parent_area_id" in checks[("areas", "ck_areas_parent_not_self")]
    assert "lower(btrim(alias))" in checks[
        ("area_aliases", "ck_area_aliases_alias_normalized")
    ]


def test_unique_alias_and_search_indexes_exist():
    with engine.connect() as connection:
        unique_rows = connection.execute(
            text(
                """
                SELECT conname
                FROM pg_constraint
                WHERE contype = 'u' AND conrelid = 'area_aliases'::regclass
                """
            )
        ).scalars().all()
        assert "uq_area_aliases_alias" in unique_rows

        index_rows = connection.execute(
            text(
                """
                SELECT tablename, indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = 'public'
                  AND tablename IN ('areas', 'properties')
                """
            )
        ).all()

    indexes = {(table, name): definition for table, name, definition in index_rows}

    assert "lower(name)" in indexes[("areas", "uq_areas_name_lower")]
    assert "(area_id, listing_type, status, price_etb)" in indexes[
        ("properties", "ix_properties_area_listing_status_price")
    ]
    assert "(bedrooms)" in indexes[("properties", "ix_properties_bedrooms")]
