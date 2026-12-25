from sqlalchemy import inspect, text

from app.db.engine import engine


def test_core_and_action_tables_exist():
    tables = set(inspect(engine).get_table_names())
    assert {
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
        "customer_preferences",
    } <= tables
    assert tables - {"alembic_version"} == {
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
        "customer_preferences",
    }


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


def test_action_tables_have_required_columns_constraints_and_foreign_keys():
    inspector = inspect(engine)

    consent_columns = {
        column["name"]: column
        for column in inspector.get_columns("consent_records")
    }
    assert "conversation_id" in consent_columns
    assert consent_columns["conversation_id"]["nullable"] is True

    lead_columns = {column["name"]: column for column in inspector.get_columns("leads")}
    assert lead_columns["consent_id"]["nullable"] is False
    assert lead_columns["property_id"]["nullable"] is True
    assert lead_columns["status"]["default"] == "'new'::text"

    viewing_columns = {
        column["name"]: column
        for column in inspector.get_columns("viewing_requests")
    }
    assert viewing_columns["property_id"]["nullable"] is False
    assert viewing_columns["conversation_id"]["nullable"] is True
    assert viewing_columns["lead_id"]["nullable"] is True
    assert viewing_columns["consent_id"]["nullable"] is True
    assert viewing_columns["status"]["default"] == "'requested'::text"

    handoff_columns = {
        column["name"]: column for column in inspector.get_columns("handoffs")
    }
    assert handoff_columns["conversation_id"]["nullable"] is True
    assert handoff_columns["lead_id"]["nullable"] is True
    assert handoff_columns["consent_id"]["nullable"] is True
    assert handoff_columns["summary"]["nullable"] is True
    assert "JSONB" in str(handoff_columns["summary"]["type"]).upper()
    assert handoff_columns["status"]["default"] == "'open'::text"

    with engine.connect() as connection:
        foreign_keys = connection.execute(
            text(
                """
                SELECT conrelid::regclass::text, conname, confdeltype
                FROM pg_constraint
                WHERE contype = 'f'
                  AND conrelid::regclass::text IN
                      ('consent_records', 'leads', 'viewing_requests', 'handoffs')
                """
            )
        ).all()
        checks = connection.execute(
            text(
                """
                SELECT conrelid::regclass::text, conname
                FROM pg_constraint
                WHERE contype = 'c'
                  AND conrelid::regclass::text IN
                      ('consent_records', 'leads', 'viewing_requests', 'handoffs')
                """
            )
        ).all()

    fk_map = {(table, name): delete_type for table, name, delete_type in foreign_keys}
    assert fk_map[("consent_records", "fk_consent_records_conversation_id_conversations")] == "r"
    assert fk_map[("leads", "fk_leads_consent_id_consent_records")] == "r"
    assert fk_map[("leads", "fk_leads_property_id_properties")] == "r"
    assert fk_map[("viewing_requests", "fk_viewing_requests_property_id_properties")] == "r"
    assert fk_map[("viewing_requests", "fk_viewing_requests_conversation_id_conversations")] == "r"
    assert fk_map[("viewing_requests", "fk_viewing_requests_lead_id_leads")] == "r"
    assert fk_map[("viewing_requests", "fk_viewing_requests_consent_id_consent_records")] == "r"
    assert fk_map[("handoffs", "fk_handoffs_property_id_properties")] == "r"
    assert fk_map[("handoffs", "fk_handoffs_conversation_id_conversations")] == "r"
    assert fk_map[("handoffs", "fk_handoffs_lead_id_leads")] == "r"
    assert fk_map[("handoffs", "fk_handoffs_consent_id_consent_records")] == "r"

    check_names = {(table, name) for table, name in checks}
    assert ("leads", "ck_leads_contact_required") in check_names
    assert ("leads", "ck_leads_status_valid") in check_names
    assert ("viewing_requests", "ck_viewing_requests_status_valid") in check_names
    assert (
        "viewing_requests",
        "ck_viewing_requests_conversation_id_not_blank",
    ) in check_names
    assert ("handoffs", "ck_handoffs_status_valid") in check_names
    assert ("handoffs", "ck_handoffs_summary_object") in check_names
    assert (
        "handoffs",
        "ck_handoffs_conversation_id_not_blank",
    ) in check_names
    assert ("consent_records", "ck_consent_records_purpose_not_blank") in check_names


def test_customer_preferences_table_has_expected_columns_and_constraints():
    inspector = inspect(engine)
    columns = {
        column["name"]: column
        for column in inspector.get_columns("customer_preferences")
    }

    assert set(columns) == {
        "conversation_id",
        "area",
        "min_budget_etb",
        "max_budget_etb",
        "bedrooms",
        "property_type",
        "listing_type",
        "furnished",
        "updated_at",
    }
    assert columns["conversation_id"]["nullable"] is False
    assert columns["area"]["nullable"] is True
    assert columns["min_budget_etb"]["nullable"] is True
    assert columns["max_budget_etb"]["nullable"] is True
    assert columns["bedrooms"]["nullable"] is True
    assert columns["property_type"]["nullable"] is True
    assert columns["listing_type"]["nullable"] is True
    assert columns["furnished"]["nullable"] is True
    assert columns["updated_at"]["nullable"] is False
    assert columns["updated_at"]["type"].timezone is True

    with engine.connect() as connection:
        foreign_keys = connection.execute(
            text(
                """
                SELECT conrelid::regclass::text, conname, confdeltype
                FROM pg_constraint
                WHERE contype = 'f'
                  AND conrelid = 'customer_preferences'::regclass
                """
            )
        ).all()
        checks = connection.execute(
            text(
                """
                SELECT conname
                FROM pg_constraint
                WHERE contype = 'c'
                  AND conrelid = 'customer_preferences'::regclass
                """
            )
        ).scalars().all()

    fk_map = {(table, name): delete_type for table, name, delete_type in foreign_keys}
    assert fk_map[
        (
            "customer_preferences",
            "fk_customer_preferences_conversation_id_conversations",
        )
    ] == "c"
    assert {
        "ck_customer_preferences_area_not_blank",
        "ck_customer_preferences_min_budget_positive",
        "ck_customer_preferences_max_budget_positive",
        "ck_customer_preferences_bedrooms_range",
        "ck_customer_preferences_property_type_valid",
        "ck_customer_preferences_listing_type_valid",
        "ck_customer_preferences_budget_order",
    } <= set(checks)
