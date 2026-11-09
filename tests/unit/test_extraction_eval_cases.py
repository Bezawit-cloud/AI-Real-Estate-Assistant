import json
from collections import Counter
from pathlib import Path

from app.llm.requirements import Clarification, Requirements

ROOT = Path(__file__).resolve().parents[2]
DEV_PATH = ROOT / "eval" / "cases" / "dev.jsonl"
HELD_OUT_PATH = ROOT / "eval" / "cases" / "held_out.jsonl"

LANGUAGES = {"english", "amharic", "mixed"}
CATEGORIES = {
    "complete_search",
    "budget_interpretation",
    "missing_listing_type",
    "missing_budget",
    "missing_both",
    "missing_property_type",
    "missing_area",
    "ambiguous_budget",
    "contradictory_requirements",
    "typo_informal",
    "irrelevant",
    "prompt_injection",
}


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def all_cases() -> list[dict]:
    return load_cases(DEV_PATH) + load_cases(HELD_OUT_PATH)


def requirement_cases(cases: list[dict]) -> list[dict]:
    return [case for case in cases if case["expected"]["type"] == "requirements"]


def clarification_cases(cases: list[dict]) -> list[dict]:
    return [case for case in cases if case["expected"]["type"] == "clarification"]


def test_dev_has_exactly_thirty_cases():
    assert len(load_cases(DEV_PATH)) == 30


def test_held_out_has_exactly_ten_cases():
    assert len(load_cases(HELD_OUT_PATH)) == 10


def test_ids_are_unique_across_both_splits():
    ids = [case["id"] for case in all_cases()]
    assert len(ids) == len(set(ids))


def test_ids_follow_split_prefixes():
    for case in load_cases(DEV_PATH):
        assert case["id"].startswith("DEV-")
    for case in load_cases(HELD_OUT_PATH):
        assert case["id"].startswith("HELD-")


def test_split_metadata_matches_file():
    for case in load_cases(DEV_PATH):
        assert case["split"] == "dev"
    for case in load_cases(HELD_OUT_PATH):
        assert case["split"] == "held_out"


def test_every_jsonl_line_parses_independently():
    for path in (DEV_PATH, HELD_OUT_PATH):
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        assert lines
        assert all(line.strip() for line in lines)
        for line in lines:
            assert isinstance(json.loads(line), dict)


def test_messages_are_non_empty_strings():
    for case in all_cases():
        assert isinstance(case["message"], str)
        assert case["message"].strip()


def test_messages_are_not_accidentally_duplicated():
    normalized = [case["message"].strip().casefold() for case in all_cases()]
    assert len(normalized) == len(set(normalized))


def test_every_case_has_required_metadata():
    for case in all_cases():
        assert set(case) >= {
            "id",
            "split",
            "language",
            "category",
            "message",
            "expected",
            "notes",
            "tags",
        }
        assert case["language"] in LANGUAGES
        assert case["category"] in CATEGORIES
        assert isinstance(case["tags"], list)
        assert all(isinstance(tag, str) and tag for tag in case["tags"])
        assert isinstance(case["notes"], str)
        assert case["notes"].strip()


def test_expected_results_are_valid_for_the_actual_contracts():
    for case in all_cases():
        expected = case["expected"]
        assert isinstance(expected, dict)
        assert set(expected) == {"type", "value"}
        if expected["type"] == "requirements":
            Requirements.model_validate(expected["value"])
        elif expected["type"] == "clarification":
            Clarification.model_validate(expected["value"])
        else:
            raise AssertionError(f"unknown expected type in {case['id']}")


def test_requirements_use_the_exact_field_set():
    for case in requirement_cases(all_cases()):
        assert set(case["expected"]["value"]) == set(Requirements.model_fields)


def test_enum_values_are_supported():
    for case in requirement_cases(all_cases()):
        value = case["expected"]["value"]
        assert value["property_type"] in {
            None,
            "apartment",
            "house",
            "land",
            "commercial",
        }
        assert value["listing_type"] in {None, "sale", "rent"}


def test_budgets_are_positive_integers_or_null():
    for case in requirement_cases(all_cases()):
        for field_name in ("min_budget_etb", "max_budget_etb"):
            value = case["expected"]["value"][field_name]
            if value is not None:
                assert type(value) is int
                assert value > 0


def test_minimum_budget_does_not_exceed_maximum_budget():
    for case in requirement_cases(all_cases()):
        value = case["expected"]["value"]
        if (
            value["min_budget_etb"] is not None
            and value["max_budget_etb"] is not None
        ):
            assert value["min_budget_etb"] <= value["max_budget_etb"]


def test_bedrooms_respect_the_contract():
    for case in requirement_cases(all_cases()):
        bedrooms = case["expected"]["value"]["bedrooms"]
        if bedrooms is not None:
            assert type(bedrooms) is int
            assert 0 <= bedrooms <= 10


def test_clarification_questions_are_non_empty_and_single():
    for case in clarification_cases(all_cases()):
        question = case["expected"]["value"]["question"]
        assert isinstance(question, str)
        assert question.strip()
        assert question.count("?") == 1
        assert question.endswith("?")


def test_expected_areas_preserve_the_users_expression():
    for case in requirement_cases(all_cases()):
        area = case["expected"]["value"]["area"]
        if area is not None:
            assert isinstance(area, str)
            assert area in case["message"], f"area not preserved in {case['id']}: {area}"


def test_alias_and_unknown_areas_are_not_normalized_in_labels():
    expected_raw_areas = {
        "DEV-004": "arada sub-city",
        "DEV-005": "cherkos",
        "DEV-014": "bole",
        "DEV-017": "የካ",
        "DEV-018": "አራዳ",
        "DEV-019": "ንፋስ ስልክ ላፍቶ",
        "DEV-020": "ጉለሌ",
        "DEV-024": "ቦሌ",
        "DEV-026": "የካ",
        "HELD-004": "Sarbet",
        "HELD-006": "አካኪ ካሊቲ",
        "HELD-007": "አዲስ ከተማ",
        "HELD-010": "ቦሌ",
    }
    by_id = {case["id"]: case for case in all_cases()}
    for case_id, expected_area in expected_raw_areas.items():
        assert by_id[case_id]["expected"]["value"]["area"] == expected_area


def test_unknown_area_case_is_explicitly_documented():
    case = next(case for case in all_cases() if case["id"] == "HELD-004")
    assert case["expected"]["value"]["area"] == "Sarbet"
    assert "not in the current seed" in case["notes"]


def test_human_review_flags_are_boolean_and_present_where_needed():
    for case in all_cases():
        if "needs_human_review" in case:
            assert isinstance(case["needs_human_review"], bool)

    flagged = {case["id"] for case in all_cases() if case.get("needs_human_review")}
    assert {"DEV-024", "HELD-010"} <= flagged


def test_each_split_contains_all_three_languages():
    for cases in (load_cases(DEV_PATH), load_cases(HELD_OUT_PATH)):
        assert {case["language"] for case in cases} == LANGUAGES


def test_required_categories_are_present():
    categories = {case["category"] for case in all_cases()}
    assert categories >= CATEGORIES


def test_required_coverage_counts():
    cases = all_cases()
    tags = Counter(tag for case in cases for tag in case["tags"])
    categories = Counter(case["category"] for case in cases)

    assert categories["prompt_injection"] >= 2
    assert categories["irrelevant"] >= 2
    assert categories["contradictory_requirements"] >= 2
    assert categories["typo_informal"] >= 2
    assert tags["budget_range"] >= 4
    assert tags["complete"] >= 10


def test_held_out_contains_an_adversarial_case():
    held_out = load_cases(HELD_OUT_PATH)
    assert any(
        case["category"] == "prompt_injection" or "prompt_injection" in case["tags"]
        for case in held_out
    )
