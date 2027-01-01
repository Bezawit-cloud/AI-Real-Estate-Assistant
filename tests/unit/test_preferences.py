from app.preferences import (
    BUDGET_CONFLICT_CLARIFICATION,
    RELATIVE_BUDGET_CLARIFICATION,
    PreferenceValues,
    format_preferences_for_prompt,
    is_temporary_message,
    merge_preferences,
    parse_preference_update,
)


def test_parse_initial_preferences_from_one_message():
    patch = parse_preference_update(
        "Find a rental apartment in Bole under 50,000 ETB with 2 bedrooms "
        "and furnished."
    )

    assert patch.changes == {
        "area": "Bole",
        "listing_type": "rent",
        "property_type": "apartment",
        "bedrooms": 2,
        "furnished": True,
        "max_budget_etb": 50_000,
    }
    assert patch.clarification is None


def test_merge_partial_update_preserves_omitted_fields():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        max_budget_etb=50_000,
        furnished=True,
    )
    patch = parse_preference_update("Change area to Yeka.")

    merged = merge_preferences(current, patch)

    assert merged.values.area == "Yeka"
    assert merged.values.listing_type == "rent"
    assert merged.values.property_type == "apartment"
    assert merged.values.bedrooms == 2
    assert merged.values.max_budget_etb == 50_000
    assert merged.values.furnished is True
    assert merged.changed_fields == ("area",)
    assert merged.clarification is None


def test_explicit_area_clear_sets_area_to_none_and_preserves_other_fields():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        max_budget_etb=50_000,
    )

    for message in (
        "Any area is fine.",
        "Clear the area preference.",
        "Area doesn't matter.",
        "I can live anywhere.",
    ):
        merged = merge_preferences(
            current,
            parse_preference_update(message),
        )
        assert merged.values.area is None
        assert merged.values.listing_type == "rent"
        assert merged.values.max_budget_etb == 50_000
        assert merged.changed_fields == ("area",)


def test_explicit_budget_clear_handles_max_min_and_both():
    current = PreferenceValues(
        min_budget_etb=20_000,
        max_budget_etb=50_000,
    )

    max_cleared = merge_preferences(
        current,
        parse_preference_update("Clear max budget."),
    )
    assert max_cleared.values.min_budget_etb == 20_000
    assert max_cleared.values.max_budget_etb is None

    min_cleared = merge_preferences(
        current,
        parse_preference_update("Clear min budget."),
    )
    assert min_cleared.values.min_budget_etb is None
    assert min_cleared.values.max_budget_etb == 50_000

    both_cleared = merge_preferences(
        current,
        parse_preference_update("Clear budget."),
    )
    assert both_cleared.values.min_budget_etb is None
    assert both_cleared.values.max_budget_etb is None


def test_relative_cheaper_request_updates_only_budget_from_stored_reference():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        max_budget_etb=50_000,
    )

    merged = merge_preferences(
        current,
        parse_preference_update("What about something cheaper?"),
    )

    assert merged.values.max_budget_etb == 45_000
    assert merged.values.area == "Bole"
    assert merged.values.listing_type == "rent"
    assert merged.values.property_type == "apartment"
    assert merged.values.bedrooms == 2
    assert merged.changed_fields == ("max_budget_etb",)
    assert merged.clarification is None


def test_relative_little_and_much_cheaper_use_deterministic_percentages():
    current = PreferenceValues(
        area="Yeka",
        listing_type="rent",
        max_budget_etb=50_000,
    )

    little = merge_preferences(
        current,
        parse_preference_update("A little cheaper, please."),
    )
    much = merge_preferences(
        current,
        parse_preference_update("Much cheaper."),
    )

    assert little.values.max_budget_etb == 47_500
    assert much.values.max_budget_etb == 40_000
    assert little.values.area == "Yeka"
    assert much.values.area == "Yeka"
    assert little.changed_fields == ("max_budget_etb",)
    assert much.changed_fields == ("max_budget_etb",)


def test_relative_more_expensive_updates_only_budget_and_preserves_preferences():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        furnished=True,
        max_budget_etb=50_000,
    )

    merged = merge_preferences(
        current,
        parse_preference_update("Something more expensive."),
    )

    assert merged.values.max_budget_etb == 55_000
    assert merged.values == current.model_copy(update={"max_budget_etb": 55_000})
    assert merged.changed_fields == ("max_budget_etb",)
    assert merged.clarification is None


def test_relative_budget_without_reference_asks_for_clarification():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
    )

    merged = merge_preferences(
        current,
        parse_preference_update("Something cheaper."),
    )

    assert merged.values == current
    assert merged.changed_fields == ()
    assert merged.clarification == RELATIVE_BUDGET_CLARIFICATION


def test_relative_budget_uses_min_budget_only_when_max_is_missing():
    current = PreferenceValues(min_budget_etb=20_000)

    merged = merge_preferences(
        current,
        parse_preference_update("Much more expensive."),
    )

    assert merged.values.min_budget_etb == 24_000
    assert merged.values.max_budget_etb is None
    assert merged.changed_fields == ("min_budget_etb",)


def test_relative_cheaper_with_explicit_budget_updates_budget():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        max_budget_etb=50_000,
    )

    merged = merge_preferences(
        current,
        parse_preference_update("Something cheaper under 40k in Bole."),
    )

    assert merged.values.max_budget_etb == 40_000
    assert merged.values.area == "Bole"
    assert merged.changed_fields == ("max_budget_etb",)
    assert merged.clarification is None


def test_budget_range_parses_units_and_commas():
    patch = parse_preference_update(
        "I want to buy a house in Yeka between 2 million and 3 million birr."
    )

    assert patch.changes["min_budget_etb"] == 2_000_000
    assert patch.changes["max_budget_etb"] == 3_000_000
    assert patch.changes["listing_type"] == "sale"
    assert patch.changes["property_type"] == "house"
    assert patch.changes["area"] == "Yeka"


def test_budget_keywords_parse_min_max_and_standalone_currency():
    assert parse_preference_update("min 20k max 40k").changes == {
        "min_budget_etb": 20_000,
        "max_budget_etb": 40_000,
    }
    assert parse_preference_update("change max budget to 40k").changes == {
        "max_budget_etb": 40_000,
    }
    assert parse_preference_update("change min budget to 20k").changes == {
        "min_budget_etb": 20_000,
    }
    assert parse_preference_update("I have 50,000 ETB").changes == {
        "max_budget_etb": 50_000,
    }
    assert parse_preference_update("I have 1.5 million ETB").changes == {
        "max_budget_etb": 1_500_000,
    }


def test_bedrooms_and_furnished_parse_and_clear():
    furnished = parse_preference_update(
        "I need a 2-bedroom furnished apartment."
    )
    assert furnished.changes["bedrooms"] == 2
    assert furnished.changes["furnished"] is True
    assert furnished.changes["property_type"] == "apartment"

    unfurnished = parse_preference_update(
        "I need an unfurnished 3 bedroom house."
    )
    assert unfurnished.changes["bedrooms"] == 3
    assert unfurnished.changes["furnished"] is False

    cleared = parse_preference_update(
        "Any number of bedrooms and any furnishing is fine."
    )
    assert cleared.changes["bedrooms"] is None
    assert cleared.changes["furnished"] is None


def test_studio_maps_to_zero_bedrooms():
    patch = parse_preference_update("I need a studio in CMC.")

    assert patch.changes["bedrooms"] == 0
    assert patch.changes["area"] == "CMC"


def test_budget_conflict_with_existing_range_asks_for_clarification():
    current = PreferenceValues(
        min_budget_etb=50_000,
        max_budget_etb=80_000,
    )

    merged = merge_preferences(
        current,
        parse_preference_update("Actually my max budget is 40k."),
    )

    assert merged.values == current
    assert merged.changed_fields == ()
    assert merged.clarification == BUDGET_CONFLICT_CLARIFICATION


def test_budget_conflict_inside_one_message_asks_for_clarification():
    patch = parse_preference_update("Budget between 50k and 20k.")

    assert patch.clarification == BUDGET_CONFLICT_CLARIFICATION
    assert "min_budget_etb" not in patch.changes
    assert "max_budget_etb" not in patch.changes


def test_merge_reports_no_changes_when_values_are_identical():
    current = PreferenceValues(area="Bole", listing_type="rent")

    merged = merge_preferences(
        current,
        parse_preference_update("I want to rent in Bole."),
    )

    assert merged.values == current
    assert merged.changed_fields == ()
    assert merged.clarification is None


def test_explicit_clear_for_property_listing_and_bedrooms():
    current = PreferenceValues(
        property_type="apartment",
        listing_type="rent",
        bedrooms=2,
    )

    merged = merge_preferences(
        current,
        parse_preference_update(
            "Any property type, any listing type, and any bedrooms are fine."
        ),
    )

    assert merged.values.property_type is None
    assert merged.values.listing_type is None
    assert merged.values.bedrooms is None
    assert set(merged.changed_fields) == {
        "property_type",
        "listing_type",
        "bedrooms",
    }


def test_amharic_property_and_listing_hints_are_parsed():
    patch = parse_preference_update("አፓርታማ ለመከራየት in Bole")

    assert patch.changes["property_type"] == "apartment"
    assert patch.changes["listing_type"] == "rent"
    assert patch.changes["area"] == "Bole"


def test_unrelated_message_produces_empty_patch():
    patch = parse_preference_update(
        "My phone is +251 91 123 4567 and my email is abebe@example.com."
    )

    assert patch.changes == {}
    assert patch.clarification is None


def test_format_preferences_for_prompt_lists_only_set_values():
    text = format_preferences_for_prompt(
        PreferenceValues(area="Bole", listing_type="rent")
    )

    assert "- area: Bole" in text
    assert "- listing_type: rent" in text
    assert "max_budget_etb" not in text
    assert "No saved customer preferences" in format_preferences_for_prompt(
        PreferenceValues()
    )

def test_range_parses_shared_units_and_ignores_bedroom_ranges():
    shared_units = parse_preference_update("between 2 and 3 million ETB")
    assert shared_units.changes["min_budget_etb"] == 2_000_000
    assert shared_units.changes["max_budget_etb"] == 3_000_000

    suffix_unit = parse_preference_update("50-60k")
    assert suffix_unit.changes["min_budget_etb"] == 50_000
    assert suffix_unit.changes["max_budget_etb"] == 60_000

    bedrooms_only = parse_preference_update("2-3 bedrooms with budget 50k")
    assert bedrooms_only.changes == {
        "max_budget_etb": 50_000,
    }


def test_relative_budget_deltas_never_guess_a_new_budget():
    for message in (
        "Cheaper by 10k.",
        "10k cheaper.",
        "Increase my budget by 10k.",
        "Can you go lower?",
    ):
        patch = parse_preference_update(message)

        assert patch.changes == {}
        assert patch.clarification == RELATIVE_BUDGET_CLARIFICATION


def test_minimum_suffix_sets_min_budget():
    assert parse_preference_update("50k minimum").changes == {
        "min_budget_etb": 50_000,
    }
    assert parse_preference_update("50k or more").changes == {
        "min_budget_etb": 50_000,
    }


def test_non_preference_numbers_and_phrases_do_not_create_false_updates():
    assert parse_preference_update("at least 2 bedrooms").changes == {
        "bedrooms": 2,
    }
    assert parse_preference_update("around 2 bedrooms").changes == {
        "bedrooms": 2,
    }
    assert parse_preference_update(
        "I am interested in renting an apartment."
    ).changes == {
        "listing_type": "rent",
        "property_type": "apartment",
    }
    assert parse_preference_update(
        "I want a house near the road."
    ).changes == {
        "property_type": "house",
    }
    assert parse_preference_update("I have a lot of questions.").changes == {}
    uncertain_details = parse_preference_update(
        "I need a rental apartment but I am not sure about the details."
    )
    assert uncertain_details.changes == {
        "listing_type": "rent",
        "property_type": "apartment",
    }
    assert uncertain_details.clarification is None
    assert parse_preference_update(
        "I'm not sure if I want 2 bedrooms."
    ).clarification is not None
    for message in (
        "I want to rent a house around Bole.",
        "I am looking for a home to rent aounf Bole",
        "looking to rent a house arounfd bole",
    ):
        update = parse_preference_update(message)
        assert update.changes["area"] == "Bole", message
        assert update.changes["listing_type"] == "rent", message
    typo_update = parse_preference_update(
        "im looking for hoem to live you to rent aounf bole"
    )
    assert typo_update.changes == {
        "area": "Bole",
        "listing_type": "rent",
        "property_type": "house",
    }
    fiance_update = parse_preference_update(
        "thank ypu so me and my finaavce looking for hom eto rend around bole"
    )
    assert fiance_update.changes == {
        "area": "Bole",
        "listing_type": "rent",
        "property_type": "house",
    }


def test_rephrased_area_updates_and_clears():
    assert parse_preference_update("Actually, make it Yeka.").changes == {
        "area": "Yeka",
    }
    assert parse_preference_update("What about Kirkos?").changes == {
        "area": "Kirkos",
    }
    assert parse_preference_update("I prefer Bole.").changes == {
        "area": "Bole",
    }
    for message in (
        "I don't care about area.",
        "I don't have an area preference.",
        "I'm flexible on location.",
        "I'm not particular about area.",
        "Area can be anything.",
        "It doesn't matter where.",
    ):
        assert parse_preference_update(message).changes == {"area": None}


def test_rephrased_clears_for_other_preferences():
    assert parse_preference_update(
        "2 bedrooms doesn't matter"
    ).changes == {"bedrooms": None}
    assert parse_preference_update(
        "I don't care if it's furnished."
    ).changes == {"furnished": None}
    assert parse_preference_update(
        "I don't mind renting or buying."
    ).changes == {"listing_type": None}
    assert parse_preference_update(
        "I don't have a budget limit."
    ).changes == {
        "min_budget_etb": None,
        "max_budget_etb": None,
    }
    assert parse_preference_update("Clear max price.").changes == {
        "max_budget_etb": None,
    }
    assert parse_preference_update("I don't care about max budget.").changes == {
        "max_budget_etb": None,
    }


def test_changing_mind_replaces_previous_preferences():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="house",
        bedrooms=2,
        max_budget_etb=50_000,
    )

    area_update = merge_preferences(
        current,
        parse_preference_update("I changed my mind, I want Yeka instead."),
    )
    assert area_update.values.area == "Yeka"
    assert area_update.values.listing_type == "rent"
    assert area_update.values.property_type == "house"
    assert area_update.values.bedrooms == 2

    use_update = merge_preferences(
        area_update.values,
        parse_preference_update("I don't want to rent, I want to buy."),
    )
    assert use_update.values.listing_type == "sale"

    type_update = merge_preferences(
        use_update.values,
        parse_preference_update(
            "I don't want a house, I want an apartment."
        ),
    )
    assert type_update.values.property_type == "apartment"


def test_explicit_corrections_apply_latest_values():
    assert parse_preference_update(
        "Actually I meant Yeka, not Bole."
    ).changes == {"area": "Yeka"}
    assert parse_preference_update(
        "Change the area from Bole to Yeka."
    ).changes == {"area": "Yeka"}
    assert parse_preference_update(
        "Actually Yeka, not Bole."
    ).changes == {"area": "Yeka"}
    assert parse_preference_update(
        "Actually I want an apartment instead of a house."
    ).changes == {"property_type": "apartment"}
    assert parse_preference_update(
        "Not 2 bedrooms, I meant 3 bedrooms."
    ).changes == {"bedrooms": 3}
    assert parse_preference_update(
        "I want 3 bedrooms instead of 2 bedrooms."
    ).changes == {"bedrooms": 3}

    current = PreferenceValues(area="Bole", bedrooms=2)
    corrected = merge_preferences(
        current,
        parse_preference_update("Actually I meant Yeka, not Bole."),
    )
    assert corrected.values.area == "Yeka"
    assert corrected.values.bedrooms == 2


def test_removing_outdated_preferences_clears_only_named_fields():
    current = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="house",
        bedrooms=2,
        furnished=True,
        max_budget_etb=50_000,
    )

    expected_clears = (
        ("I don't want to live in Bole anymore.", "area"),
        ("I no longer want to rent.", "listing_type"),
        ("I don't want a house anymore.", "property_type"),
        ("Remove the bedroom preference.", "bedrooms"),
        ("I no longer care about furnished.", "furnished"),
        ("Clear my max budget.", "max_budget_etb"),
    )
    for message, field_name in expected_clears:
        merged = merge_preferences(current, parse_preference_update(message))
        assert getattr(merged.values, field_name) is None, message
        other_fields = [
            name
            for name in PreferenceValues.model_fields
            if name != field_name
        ]
        for other in other_fields:
            assert getattr(merged.values, other) == getattr(
                current,
                other,
            ), (message, other)


def test_temporary_preferences_do_not_change_saved_values():
    current = PreferenceValues(
        area="Yeka",
        listing_type="rent",
        property_type="apartment",
        max_budget_etb=50_000,
    )
    message = "For now I need a 2 bedroom apartment in Bole under 40k."
    patch = parse_preference_update(message)

    assert is_temporary_message(message) is True
    assert patch.changes == {}
    assert patch.temporary_changes == {
        "area": "Bole",
        "property_type": "apartment",
        "bedrooms": 2,
        "max_budget_etb": 40_000,
    }

    merged = merge_preferences(current, patch)
    assert merged.values == current
    assert merged.changed_fields == ()
    assert merged.temporary_changes == patch.temporary_changes


def test_ambiguous_preferences_are_not_saved_permanently():
    current = PreferenceValues(area="Bole", bedrooms=2)
    cases = (
        ("Maybe in Yeka.", "area"),
        ("I prefer Bole or Yeka.", "area"),
        ("I need 2 or 3 bedrooms.", "bedrooms"),
        ("Maybe around 40k.", "max_budget_etb"),
    )
    for message, field_name in cases:
        patch = parse_preference_update(message)
        assert patch.changes == {}, message
        assert patch.clarification is not None, message
        merged = merge_preferences(current, patch)
        assert merged.values == current, message
        assert merged.changed_fields == (), message

    ambiguous_temporal = parse_preference_update(
        "For now maybe I want 2 bedrooms."
    )
    assert ambiguous_temporal.temporary_changes == {}
    assert ambiguous_temporal.clarification is not None
