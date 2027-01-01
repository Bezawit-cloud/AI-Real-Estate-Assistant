"""Unit tests for the deterministic Week 4 grounding checker."""

from __future__ import annotations

from copy import deepcopy

import pytest

from app.grounding import ClaimResult, GroundingResult, check_grounding
from app.llm.client import ToolResult


P346_SUMMARY = {
    "id": 346,
    "title": "SYNTH-001 | 2-bedroom apartment with balcony",
    "listing_type": "rent",
    "property_type": "apartment",
    "area": {"id": 91, "name": "Bole"},
    "price_etb": 55000,
    "price_period": "month",
    "bedrooms": 2,
    "bathrooms": 2,
    "size_sqm": 95.0,
    "furnished": True,
    "status": "available",
}

P346_DETAILS = {
    **P346_SUMMARY,
    "address_text": "Fictional address SYNTH-001, Bole",
    "amenities": ["elevator", "gym", "parking", "security", "water tank"],
    "description": (
        "SYNTH-001. Fictional listing for demonstration only. A bright "
        "two-bedroom apartment with a small balcony, shared gym, and backup water."
    ),
    "is_synthetic": True,
    "created_at": "2026-10-01T00:00:00+00:00",
    "updated_at": "2026-10-01T00:00:00+00:00",
}

P347_SUMMARY = {
    "id": 347,
    "title": "SYNTH-002 | 3-bedroom apartment with open kitchen",
    "listing_type": "sale",
    "property_type": "apartment",
    "area": {"id": 91, "name": "Bole"},
    "price_etb": 18500000,
    "price_period": "total",
    "bedrooms": 3,
    "bathrooms": 2,
    "size_sqm": 135.0,
    "furnished": False,
    "status": "available",
}

P348_SUMMARY = {
    "id": 348,
    "title": "SYNTH-003 | 4-bedroom family house with garden",
    "listing_type": "sale",
    "property_type": "house",
    "area": {"id": 91, "name": "Bole"},
    "price_etb": 42000000,
    "price_period": "total",
    "bedrooms": 4,
    "bathrooms": 4,
    "size_sqm": 320.0,
    "furnished": True,
    "status": "reserved",
}

P350_DETAILS = {
    "id": 350,
    "title": "SYNTH-005 | Fenced corner land plot",
    "listing_type": "sale",
    "property_type": "land",
    "area": {"id": 91, "name": "Bole"},
    "price_etb": 32000000,
    "price_period": "total",
    "bedrooms": None,
    "bathrooms": None,
    "size_sqm": 600.0,
    "furnished": None,
    "status": "available",
    "address_text": "Fictional address SYNTH-005, Bole",
    "amenities": ["fenced", "access road", "electricity nearby", "water line"],
    "description": (
        "SYNTH-005. Fictional listing for demonstration only. A fenced corner "
        "plot with road access, a water line, and electricity nearby."
    ),
    "is_synthetic": True,
}

P355_DETAILS = {
    "id": 355,
    "title": "SYNTH-010 | Residential land plot with road access",
    "listing_type": "sale",
    "property_type": "land",
    "area": {"id": 92, "name": "Kirkos"},
    "price_etb": 18000000,
    "price_period": "total",
    "bedrooms": None,
    "bathrooms": None,
    "size_sqm": 400.0,
    "furnished": None,
    "status": "reserved",
    "address_text": "Fictional address SYNTH-010, Kirkos",
    "amenities": [],
    "description": (
        "SYNTH-010. Fictional listing for demonstration only. A residential "
        "land plot with road access and a compact rectangular shape."
    ),
    "is_synthetic": True,
}

P359_SUMMARY = {
    "id": 359,
    "title": "SYNTH-014 | 3-bedroom house with private entrance",
    "listing_type": "sale",
    "property_type": "house",
    "area": {"id": 93, "name": "Arada"},
    "price_etb": 22000000,
    "price_period": "total",
    "bedrooms": 3,
    "bathrooms": 2,
    "size_sqm": 180.0,
    "furnished": True,
    "status": "available",
}

P360_DETAILS = {
    "id": 360,
    "title": "SYNTH-015 | Level land plot for a family home",
    "listing_type": "sale",
    "property_type": "land",
    "area": {"id": 93, "name": "Arada"},
    "price_etb": 14000000,
    "price_period": "total",
    "bedrooms": None,
    "bathrooms": None,
    "size_sqm": 300.0,
    "furnished": None,
    "status": "available",
    "address_text": "Fictional address SYNTH-015, Arada",
    "amenities": None,
    "description": (
        "SYNTH-015. Fictional listing for demonstration only. A level land plot "
        "suitable for a small family home."
    ),
    "is_synthetic": True,
}

P378_SUMMARY = {
    "id": 378,
    "title": "SYNTH-033 | 2-bedroom apartment with secure entry",
    "listing_type": "sale",
    "property_type": "apartment",
    "area": {"id": 97, "name": "Kolfe Keranio"},
    "price_etb": 8500000,
    "price_period": "total",
    "bedrooms": 2,
    "bathrooms": 1,
    "size_sqm": 78.0,
    "furnished": False,
    "status": "available",
}


def search_payload(*properties, resolved_area=None):
    return {
        "status": "ok",
        "data": {
            "count": len(properties),
            "limit": 20,
            "resolved_area": resolved_area,
            "properties": [deepcopy(prop) for prop in properties],
        },
    }


def details_payload(prop):
    return {
        "status": "ok",
        "data": {"found": True, "property": deepcopy(prop)},
    }


def results(name, payload, call_id="call-1"):
    return [{"call_id": call_id, "name": name, "result": payload}]


def search_results(*properties, resolved_area=None):
    return results(
        "search_properties",
        search_payload(*properties, resolved_area=resolved_area),
    )


def details_results(*properties):
    return [
        {
            "call_id": f"call-{index}",
            "name": "get_property_details",
            "result": details_payload(prop),
        }
        for index, prop in enumerate(properties, start=1)
    ]


def violations(result: GroundingResult) -> list[ClaimResult]:
    return list(result.violations)


def test_correct_search_summary_claims_are_grounded():
    reply = (
        "Property 346 is a 2-bedroom, 2-bathroom apartment in Bole renting for "
        "55,000 ETB per month. It is 95 sqm, furnished, and available."
    )

    result = check_grounding(reply, search_results(P346_SUMMARY))

    assert isinstance(result, GroundingResult)
    assert result.is_grounded
    assert result.violations == ()
    fields = {claim.field for claim in result.supported}
    assert {
        "property_id",
        "price_etb",
        "price_period",
        "bedrooms",
        "bathrooms",
        "area",
        "size_sqm",
        "furnished",
        "status",
    } <= fields


def test_correct_details_claims_are_grounded():
    reply = (
        "Property 346 is at Fictional address SYNTH-001, Bole. It has an "
        "elevator, gym, parking, security, and a water tank, plus a balcony "
        "and backup water."
    )

    result = check_grounding(reply, details_results(P346_DETAILS))

    assert result.is_grounded, result.violations
    assert any(claim.field == "address_text" for claim in result.supported)
    assert any(claim.field == "amenities" for claim in result.supported)
    assert any(claim.field == "description" for claim in result.supported)


@pytest.mark.parametrize(
    ("reply", "field", "claimed"),
    [
        ("Property 346 rents for 60,000 ETB per month.", "price_etb", 60000),
        ("Property 346 is 120 sqm.", "size_sqm", 120),
        ("Property 346 has 3 bedrooms.", "bedrooms", 3),
        ("Property 346 has 1 bathroom.", "bathrooms", 1),
        ("Property 346 is located in Arada.", "area", "Arada"),
        ("Property 346 is unfurnished.", "furnished", False),
        ("Property 346 is reserved.", "status", "reserved"),
    ],
)
def test_incorrect_scalar_claims(reply, field, claimed):
    result = check_grounding(reply, search_results(P346_SUMMARY))

    matched = [
        claim
        for claim in result.contradicted
        if claim.field == field and claim.claimed_value == claimed
    ]
    assert matched, violations(result)
    assert not result.is_grounded


def test_correct_scalar_claim_control():
    result = check_grounding(
        "Property 346 is a 2-bedroom apartment in Bole.",
        search_results(P346_SUMMARY),
    )

    assert result.is_grounded, result.violations
    assert any(
        claim.field == "bedrooms" and claim.claimed_value == 2
        for claim in result.supported
    )
    assert any(
        claim.field == "area" and claim.claimed_value == "bole"
        for claim in result.supported
    )


def test_negated_status_words_are_checked():
    available_not_sold = check_grounding(
        "Property 346 is not sold.",
        search_results(P346_SUMMARY),
    )
    reserved_is_reserved = check_grounding(
        "Property 348 is not reserved.",
        details_results(P348_SUMMARY),
    )

    assert available_not_sold.is_grounded, available_not_sold.violations
    assert reserved_is_reserved.is_grounded is False
    assert [(c.field, c.status) for c in reserved_is_reserved.violations] == [
        ("status", "contradicted")
    ]


def test_wrong_price_period_is_contradicted():
    result = check_grounding(
        "Property 346 rents for 55,000 ETB per year.",
        search_results(P346_SUMMARY),
    )

    assert result.is_grounded is False
    assert [(c.field, c.status) for c in result.violations] == [
        ("price_period", "contradicted")
    ]
    assert result.contradicted[0].evidence == "month"


@pytest.mark.parametrize(
    "reply",
    [
        "Property 900 costs 8M ETB total.",
        "Property 900 costs 8,000,000 ETB total.",
        "Property 900 costs ETB 8 million.",
        "Property 900 costs 8 million birr.",
        "Property 900 costs 8.0M ETB.",
    ],
)
def test_price_formatting_variations_match_the_same_amount(reply):
    prop = {
        "id": 900,
        "title": "SYNTH-900 | Test property",
        "listing_type": "sale",
        "property_type": "apartment",
        "area": {"id": 91, "name": "Bole"},
        "price_etb": 8000000,
        "price_period": "total",
        "bedrooms": 2,
        "bathrooms": 1,
        "size_sqm": 80.0,
        "furnished": False,
        "status": "available",
    }

    result = check_grounding(reply, search_results(prop))

    assert result.is_grounded, result.violations
    price_claim = next(c for c in result.claims if c.field == "price_etb")
    assert price_claim.status == "supported"
    assert price_claim.claimed_value == 8000000


def test_wrong_compact_price_is_contradicted():
    result = check_grounding(
        "Property 378 costs 8M ETB.",
        details_results(P378_SUMMARY),
    )

    assert result.is_grounded is False
    price_claim = next(c for c in result.claims if c.field == "price_etb")
    assert price_claim.status == "contradicted"
    assert price_claim.claimed_value == 8000000
    assert price_claim.evidence == 8500000


def test_compact_and_grouped_prices_match_real_dataset_values():
    reply = (
        "Property 348 costs 42M ETB total. Property 378 costs 8.5M ETB total."
    )
    payload = search_payload(P348_SUMMARY, P378_SUMMARY)

    result = check_grounding(reply, results("search_properties", payload))

    assert result.is_grounded, result.violations
    prices = [
        claim for claim in result.supported if claim.field == "price_etb"
    ]
    assert {claim.claimed_value for claim in prices} == {42000000, 8500000}


@pytest.mark.parametrize(
    ("reply", "property_data", "expected"),
    [
        ("Property 346 rents for 55k ETB per month.", P346_SUMMARY, 55000),
        ("Property 378 costs 8.5M ETB total.", P378_SUMMARY, 8500000),
        ("Property 378 costs 8,500,000 ETB total.", P378_SUMMARY, 8500000),
        ("Property 348 costs 42 million ETB total.", P348_SUMMARY, 42000000),
    ],
)
def test_required_price_formatting_variants(
    reply, property_data, expected
):
    result = check_grounding(reply, search_results(property_data))

    assert result.is_grounded, result.violations
    price_claim = next(c for c in result.claims if c.field == "price_etb")
    assert price_claim.status == "supported"
    assert price_claim.claimed_value == expected


def test_invented_amenity_with_details_is_contradicted():
    result = check_grounding(
        "Property 346 has a swimming pool.",
        details_results(P346_DETAILS),
    )

    assert result.is_grounded is False
    assert [(c.field, c.status) for c in result.violations] == [
        ("amenities", "contradicted")
    ]
    assert result.violations[0].evidence == P346_DETAILS["amenities"]


def test_amenity_absent_from_summary_is_unsupported_not_contradicted():
    result = check_grounding(
        "Property 346 has a gym.",
        search_results(P346_SUMMARY),
    )

    assert result.is_grounded is False
    assert [(c.field, c.status) for c in result.violations] == [
        ("amenities", "unsupported")
    ]
    assert result.violations[0].reason == "field_absent_from_tool_results"


def test_amenity_supported_after_details_are_fetched():
    result = check_grounding(
        "Property 346 has a gym and parking.",
        details_results(P346_DETAILS),
    )

    assert result.is_grounded, result.violations


def test_missing_information_is_not_treated_as_absence():
    null_result = check_grounding(
        "Property 360 has no amenities.",
        details_results(P360_DETAILS),
    )
    missing_info_reply = check_grounding(
        "I don't have parking information for property 360.",
        details_results(P360_DETAILS),
    )

    assert null_result.is_grounded is False
    assert [(c.field, c.status) for c in null_result.violations] == [
        ("amenities", "unsupported")
    ]
    assert null_result.violations[0].reason == "value_is_null_unknown"
    assert missing_info_reply.is_grounded


def test_empty_amenity_list_means_none_and_proves_absence():
    no_amenities = check_grounding(
        "Property 355 has no amenities.",
        details_results(P355_DETAILS),
    )
    has_gym = check_grounding(
        "Property 355 has a gym.",
        details_results(P355_DETAILS),
    )

    assert no_amenities.is_grounded, no_amenities.violations
    assert has_gym.is_grounded is False
    assert [(c.field, c.status) for c in has_gym.violations] == [
        ("amenities", "contradicted")
    ]


def test_null_furnished_is_unknown_not_false():
    result = check_grounding(
        "Property 350 is unfurnished.",
        details_results(P350_DETAILS),
    )

    assert result.is_grounded is False
    assert [(c.field, c.status, c.reason) for c in result.violations] == [
        ("furnished", "unsupported", "value_is_null_unknown")
    ]


def test_wrong_property_attribution_uses_the_referenced_id():
    payload = search_payload(P346_SUMMARY, P359_SUMMARY)
    wrong_area = check_grounding(
        "Property 346 is in Arada.",
        results("search_properties", payload),
    )
    wrong_counts = check_grounding(
        "Property 346 has 4 bedrooms and is reserved.",
        details_results(P346_DETAILS, P348_SUMMARY),
    )

    assert wrong_area.is_grounded is False
    assert any(
        claim.field == "area"
        and claim.property_id == 346
        and claim.status == "contradicted"
        for claim in wrong_area.violations
    )
    assert wrong_counts.is_grounded is False
    assert {
        (claim.field, claim.status, claim.property_id)
        for claim in wrong_counts.violations
    } == {
        ("bedrooms", "contradicted", 346),
        ("status", "contradicted", 346),
    }


def test_unknown_property_id_is_unsupported():
    result = check_grounding(
        "Property 348 is available.",
        search_results(P346_SUMMARY),
    )

    assert result.is_grounded is False
    assert all(claim.status == "unsupported" for claim in result.violations)
    assert {
        (claim.field, claim.property_id, claim.reason)
        for claim in result.violations
    } == {
        ("property_id", 348, "property_not_in_tool_results"),
        ("status", 348, "property_not_in_tool_results"),
    }


def test_wrong_title_mention_is_contradicted():
    result = check_grounding(
        "Property 346 is titled SYNTH-002 | 3-bedroom apartment with open kitchen.",
        details_results(P346_DETAILS, P347_SUMMARY),
    )

    assert result.is_grounded is False
    assert any(
        claim.field == "property_title"
        and claim.property_id == 346
        and claim.status == "contradicted"
        for claim in result.violations
    )
    assert any(
        claim.field == "bedrooms" and claim.status == "contradicted"
        for claim in result.violations
    )


def test_synth_code_attribution_requires_exact_code_boundary():
    first = {**P346_SUMMARY, "id": 901, "title": "SYNTH-010 | First property"}
    second = {
        **P346_SUMMARY,
        "id": 902,
        "title": "SYNTH-0010 | Second property",
        "area": {"id": 93, "name": "Arada"},
    }

    result = check_grounding(
        "SYNTH-0010 is located in Arada.",
        search_results(first, second),
    )

    assert result.is_grounded, result.violations
    assert any(
        claim.field == "property_title"
        and claim.property_id == 902
        and claim.status == "supported"
        for claim in result.supported
    )
    assert any(
        claim.field == "area"
        and claim.property_id == 902
        and claim.status == "supported"
        for claim in result.supported
    )


def test_full_title_mention_binds_field_claims_to_matching_property():
    result = check_grounding(
        "SYNTH-003 | 4-bedroom family house with garden is reserved at "
        "42,000,000 ETB with 4 bedrooms and 4 bathrooms in Bole.",
        search_results(P348_SUMMARY),
    )

    assert result.is_grounded, result.violations
    assert {
        (claim.field, claim.property_id)
        for claim in result.supported
    } >= {
        ("bedrooms", 348),
        ("bathrooms", 348),
        ("price_etb", 348),
        ("status", 348),
        ("area", 348),
    }


def test_ambiguous_property_reference_is_unsupported():
    result = check_grounding(
        "The apartment costs 55,000 ETB per month.",
        search_results(P346_SUMMARY, P347_SUMMARY),
    )

    assert result.is_grounded is False
    assert {
        (claim.field, claim.status, claim.property_id, claim.reason)
        for claim in result.violations
    } == {
        ("price_etb", "unsupported", None, "ambiguous_property_reference"),
        ("price_period", "unsupported", None, "ambiguous_property_reference"),
    }


def test_missing_description_in_summary_is_unsupported_until_details():
    summary_result = check_grounding(
        "Property 346 has backup water.",
        search_results(P346_SUMMARY),
    )
    details_result = check_grounding(
        "Property 346 has backup water.",
        details_results(P346_DETAILS),
    )

    assert summary_result.is_grounded is False
    assert [(c.field, c.status, c.reason) for c in summary_result.violations] == [
        ("description", "unsupported", "field_absent_from_tool_results")
    ]
    assert details_result.is_grounded, details_result.violations


def test_address_requires_details_and_mismatch_is_contradicted():
    summary_result = check_grounding(
        "Property 346 is at Fictional address SYNTH-001, Bole.",
        search_results(P346_SUMMARY),
    )
    correct = check_grounding(
        "Property 346's address is Fictional address SYNTH-001, Bole.",
        details_results(P346_DETAILS),
    )
    wrong = check_grounding(
        "Property 346's address is Example Street 12, Bole.",
        details_results(P346_DETAILS),
    )
    negated = check_grounding(
        "Property 346 is not at Fictional address SYNTH-001, Bole.",
        details_results(P346_DETAILS),
    )

    assert summary_result.is_grounded is False
    assert any(
        c.field == "address_text" and c.status == "unsupported"
        for c in summary_result.violations
    )
    assert correct.is_grounded, correct.violations
    assert any(
        c.field == "address_text" and c.status == "contradicted"
        for c in wrong.violations
    )
    assert any(
        c.field == "address_text" and c.status == "contradicted"
        for c in negated.violations
    )


def test_description_absence_is_not_proven_by_unmentioned_text():
    result = check_grounding(
        "Property 346 does not have a private entrance.",
        details_results(P346_DETAILS),
    )

    assert result.is_grounded is False
    assert any(
        claim.field == "description" and claim.status == "unsupported"
        for claim in result.violations
    )


def test_previous_turn_or_empty_evidence_is_not_accepted():
    result = check_grounding(
        "Property 346 costs 55,000 ETB per month.",
        [],
    )
    unrelated_current_turn = check_grounding(
        "Property 346 costs 55,000 ETB per month.",
        details_results(P348_SUMMARY),
    )

    assert result.is_grounded is False
    assert {c.status for c in result.violations} == {"unsupported"}
    assert any(
        c.field == "price_etb" and c.reason == "no_property_tool_result"
        for c in result.violations
    )
    assert unrelated_current_turn.is_grounded is False
    assert any(
        c.property_id == 346 and c.reason == "property_not_in_tool_results"
        for c in unrelated_current_turn.violations
    )


def test_tool_error_results_provide_no_evidence():
    error_results = [
        {
            "call_id": "call-1",
            "name": "search_properties",
            "result": {
                "status": "error",
                "error": {"code": "invalid_arguments", "message": "Invalid arguments."},
            },
        }
    ]

    result = check_grounding(
        "Property 346 costs 55,000 ETB per month.",
        error_results,
    )

    assert result.is_grounded is False
    assert all(claim.status == "unsupported" for claim in result.violations)


def test_accepts_trace_dict_direct_tool_result_and_raw_payload_shapes():
    payload = search_payload(P346_SUMMARY)
    trace_shape = results("search_properties", payload)
    direct_tool_result = [
        ToolResult(call_id="call-1", name="search_properties", result=payload)
    ]
    raw_payload = [payload]
    reply = "Property 346 costs 55,000 ETB per month."

    for shape in (trace_shape, direct_tool_result, raw_payload):
        result = check_grounding(reply, shape)
        assert result.is_grounded, (shape, result.violations)


def test_no_results_reply_is_not_flagged_as_an_unsupported_property_claim():
    empty_search = results(
        "search_properties",
        search_payload(
            resolved_area={
                "raw": "Bole",
                "area_id": 91,
                "canonical_name": "Bole",
                "matched_alias": None,
            }
        ),
    )

    result = check_grounding(
        "There are no available properties in Bole with 2 bedrooms under 60,000 ETB.",
        empty_search,
    )

    assert result.is_grounded, result.violations


def test_no_results_clause_is_not_bound_to_an_alternative_property():
    alternative = {
        **P348_SUMMARY,
        "area": {"id": 94, "name": "Gulele"},
    }
    payload = {
        "status": "ok",
        "data": {
            "match_status": "no_match",
            "count": 0,
            "limit": 20,
            "resolved_area": {
                "raw": "Bole",
                "area_id": 91,
                "canonical_name": "Bole",
                "matched_alias": None,
            },
            "properties": [],
            "alternatives": [
                {
                    "is_match": False,
                    "relaxed_filter": "area",
                    "unmet_requirements": ["area=Bole"],
                    "explanation": "Alternative in a different area.",
                    "property": deepcopy(alternative),
                }
            ],
        },
    }

    result = check_grounding(
        "Congratulations on your wedding! I couldn't find a rental house in "
        "Bole right now. As an alternative, Property 348 is a 4-bedroom house "
        "in Gulele for 42,000,000 ETB total.",
        results("search_properties", payload),
    )

    assert result.is_grounded, result.violations


def test_search_request_framing_is_not_treated_as_a_property_area_claim():
    alternative = {
        **P348_SUMMARY,
        "area": {"id": 94, "name": "Gulele"},
    }
    payload = {
        "status": "ok",
        "data": {
            "match_status": "no_match",
            "count": 0,
            "limit": 20,
            "properties": [],
            "alternatives": [
                {
                    "is_match": False,
                    "relaxed_filter": "area",
                    "unmet_requirements": ["area"],
                    "explanation": "Alternative in a different area.",
                    "property": deepcopy(alternative),
                }
            ],
        },
    }

    result = check_grounding(
        "You asked for a rental house in Bole. I couldn't find an exact "
        "match. As an alternative, Property 348 is a 4-bedroom house in "
        "Gulele for 42,000,000 ETB total.",
        results("search_properties", payload),
    )

    assert result.is_grounded, result.violations


def test_budget_constraint_is_not_compared_as_a_property_price():
    result = check_grounding(
        "I found a listing under 60,000 ETB. Property 346 rents for 55,000 ETB per month.",
        search_results(P346_SUMMARY),
    )

    assert result.is_grounded, result.violations
    assert any(
        claim.field == "price_etb" and claim.claimed_value == 55000
        for claim in result.supported
    )


@pytest.mark.parametrize(
    "reply",
    [
        "Property 348 has parking available.",
        "Property 348 has reserved parking.",
        "Property 348 has available parking.",
        "Property 348 has amenities available.",
        "Parking is available at property 348.",
    ],
)
def test_status_checks_ignore_unrelated_amenity_availability_phrases(reply):
    result = check_grounding(reply, search_results(P348_SUMMARY))

    assert all(claim.field != "status" for claim in result.claims)


def test_status_checks_still_detect_property_availability_claims():
    result = check_grounding(
        "Property 348 has a garden and is available.",
        details_results({**P348_SUMMARY, "amenities": ["garden"]}),
    )

    assert result.is_grounded is False
    assert any(
        claim.field == "status"
        and claim.status == "contradicted"
        and claim.property_id == 348
        and claim.claimed_value == "available"
        for claim in result.violations
    )
