"""Dataset and regression tests for eval/cases/grounding.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.grounding import check_grounding

ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = ROOT / "eval" / "cases" / "grounding.jsonl"
VALID_STATUSES = {"supported", "contradicted", "unsupported"}
REQUIRED_CATEGORIES = {
    "correct_claims",
    "incorrect_price",
    "invented_amenity",
    "missing_information",
    "null_vs_empty",
    "price_formatting",
    "wrong_property_attribution",
    "ambiguous_property_reference",
    "current_turn_only",
    "address",
    "description",
}


def load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def violation_key(violation: dict) -> tuple[str, str, int | None]:
    return (
        violation["field"],
        violation["status"],
        violation["property_id"],
    )


def actual_violation_keys(case: dict) -> list[tuple[str, str, int | None]]:
    result = check_grounding(case["reply"], case["tool_results"])
    return sorted(
        (claim.field, claim.status, claim.property_id)
        for claim in result.violations
    )


def test_dataset_has_at_least_twenty_unique_cases():
    cases = load_cases()

    assert len(cases) >= 20
    assert len({case["id"] for case in cases}) == len(cases)
    assert all(case["id"].startswith("GR-") for case in cases)


def test_every_jsonl_line_parses_independently():
    raw = CASES_PATH.read_text(encoding="utf-8")
    lines = raw.splitlines()

    assert lines
    assert all(line.strip() for line in lines)
    for line in lines:
        assert isinstance(json.loads(line), dict)


def test_cases_have_required_metadata_and_shapes():
    for case in load_cases():
        assert set(case) >= {
            "id",
            "category",
            "reply",
            "tool_results",
            "expected",
            "why",
        }
        assert isinstance(case["category"], str) and case["category"].strip()
        assert isinstance(case["reply"], str) and case["reply"].strip()
        assert isinstance(case["why"], str) and case["why"].strip()
        assert isinstance(case["tool_results"], list)
        assert isinstance(case["expected"], dict)
        assert set(case["expected"]) == {"grounded", "violations"}
        assert isinstance(case["expected"]["grounded"], bool)
        assert isinstance(case["expected"]["violations"], list)

        if case["expected"]["grounded"]:
            assert case["expected"]["violations"] == []
        else:
            assert case["expected"]["violations"]

        for violation in case["expected"]["violations"]:
            assert set(violation) == {"field", "status", "property_id"}
            assert violation["status"] in VALID_STATUSES
            assert violation["status"] != "supported"
            assert isinstance(violation["field"], str) and violation["field"]
            assert violation["property_id"] is None or isinstance(
                violation["property_id"], int
            )


def test_cases_cover_required_categories_and_both_outcomes():
    cases = load_cases()
    categories = {case["category"] for case in cases}

    assert REQUIRED_CATEGORIES <= categories
    assert any(case["expected"]["grounded"] for case in cases)
    assert any(not case["expected"]["grounded"] for case in cases)
    assert any(
        violation["status"] == "contradicted"
        for case in cases
        for violation in case["expected"]["violations"]
    )
    assert any(
        violation["status"] == "unsupported"
        for case in cases
        for violation in case["expected"]["violations"]
    )


def test_tool_results_use_agent_trace_shape():
    for case in load_cases():
        for result in case["tool_results"]:
            assert set(result) == {"call_id", "name", "result"}
            assert isinstance(result["call_id"], str) and result["call_id"]
            assert result["name"] in {
                "search_properties",
                "get_property_details",
            }
            assert isinstance(result["result"], dict)
            assert result["result"].get("status") == "ok"
            assert isinstance(result["result"].get("data"), dict)


@pytest.mark.parametrize("case", load_cases(), ids=lambda case: case["id"])
def test_every_case_matches_expected_grounding(case):
    result = check_grounding(case["reply"], case["tool_results"])
    expected = case["expected"]
    expected_keys = sorted(
        violation_key(violation) for violation in expected["violations"]
    )

    assert result.is_grounded is expected["grounded"]
    assert sorted(
        (claim.field, claim.status, claim.property_id)
        for claim in result.violations
    ) == expected_keys
