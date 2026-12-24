"""Tests for the Week 4 grounding report runner."""

from __future__ import annotations

import json

import pytest

from app.grounding.evaluation import (
    CASES_PATH,
    DatasetError,
    GroundingEvalCase,
    evaluate_cases,
    evaluate_dataset,
    load_cases,
    main,
    render_report,
)


P346 = {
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


def search_tool_results(properties):
    return [
        {
            "call_id": "call-1",
            "name": "search_properties",
            "result": {
                "status": "ok",
                "data": {
                    "count": len(properties),
                    "limit": 20,
                    "resolved_area": None,
                    "properties": properties,
                },
            },
        }
    ]


def case_row(
    case_id="GR-900",
    *,
    category="correct_claims",
    reply="Property 346 is in Bole.",
    tool_results=None,
    expected_grounded=True,
    violations=None,
):
    return {
        "id": case_id,
        "category": category,
        "reply": reply,
        "tool_results": (
            tool_results
            if tool_results is not None
            else search_tool_results([P346])
        ),
        "expected": {
            "grounded": expected_grounded,
            "violations": violations or [],
        },
        "why": "Synthetic runner test case.",
    }


def write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_real_grounding_dataset_runner_reports_zero_failures():
    evaluation = evaluate_dataset()

    assert evaluation.cases_total == len(load_cases())
    assert evaluation.cases_total >= 20
    assert evaluation.metrics.passed_cases == evaluation.cases_total
    assert evaluation.metrics.failed_cases == 0
    assert evaluation.metrics.supported_claims > 0
    assert evaluation.metrics.contradicted_claims > 0
    assert evaluation.metrics.unsupported_claims > 0
    assert evaluation.metrics.expected_grounded_cases > 0
    assert evaluation.metrics.expected_ungrounded_cases > 0
    assert sum(evaluation.category_coverage.values()) == evaluation.cases_total
    assert sum(evaluation.failure_counts.values()) == 0


def test_render_report_contains_required_sections_and_counts():
    evaluation = evaluate_dataset()
    report = render_report(evaluation)

    assert "# Week 4 grounding evaluation" in report
    assert f"- Cases: {evaluation.cases_total}" in report
    assert f"- Passed: {evaluation.cases_total}/{evaluation.cases_total}" in report
    assert "| supported |" in report
    assert "| contradicted |" in report
    assert "| unsupported |" in report
    assert "## Category coverage" in report
    assert "## Failures" in report
    assert "- None." in report
    assert evaluation.dataset_version in report


def test_report_is_deterministic_across_runs():
    first = render_report(evaluate_dataset())
    second = render_report(evaluate_dataset())

    assert first == second


def test_failed_case_and_failure_counts_are_reported(tmp_path):
    path = write_jsonl(
        tmp_path / "grounding.jsonl",
        [
            case_row(),
            case_row(
                "GR-901",
                category="incorrect_price",
                reply="Property 346 rents for 60,000 ETB per month.",
                expected_grounded=True,
            ),
        ],
    )
    evaluation = evaluate_dataset(path)

    assert evaluation.metrics.total_cases == 2
    assert evaluation.metrics.passed_cases == 1
    assert evaluation.metrics.failed_cases == 1
    assert evaluation.metrics.contradicted_claims == 1
    assert evaluation.failure_counts["grounded_status_mismatch"] == 1
    assert evaluation.failure_counts["violation_signature_mismatch"] == 1
    assert [result.case.id for result in evaluation.failed_results] == ["GR-901"]

    report = render_report(evaluation)
    assert "- **GR-901** (incorrect_price):" in report
    assert "expected grounded=True, actual grounded=False" in report
    assert "expected violations=[], actual violations=" in report


def test_runner_handles_unsupported_claims_and_signature_mismatch(tmp_path):
    path = write_jsonl(
        tmp_path / "grounding.jsonl",
        [
            case_row(
                "GR-902",
                category="invented_amenity",
                reply="Property 346 has a swimming pool.",
                expected_grounded=False,
                violations=[
                    {
                        "field": "amenities",
                        "status": "unsupported",
                        "property_id": 346,
                    }
                ],
            )
        ],
    )
    evaluation = evaluate_dataset(path)

    assert evaluation.metrics.unsupported_claims == 1
    assert evaluation.metrics.failed_cases == 0


def test_loader_rejects_duplicate_ids_and_bad_rows(tmp_path):
    duplicate = write_jsonl(
        tmp_path / "duplicate.jsonl",
        [case_row("GR-1"), case_row("GR-1")],
    )
    with pytest.raises(DatasetError, match="duplicate id"):
        load_cases(duplicate)

    invalid = case_row("GR-2")
    invalid["expected"]["grounded"] = False
    invalid_path = write_jsonl(tmp_path / "invalid.jsonl", [invalid])
    with pytest.raises(DatasetError, match="must list at least one violation"):
        load_cases(invalid_path)


def test_cli_writes_report_and_returns_one_when_cases_fail(tmp_path):
    output = tmp_path / "report.md"
    assert main(["--cases", str(CASES_PATH), "--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8").startswith(
        "# Week 4 grounding evaluation"
    )

    failing = write_jsonl(
        tmp_path / "failing.jsonl",
        [
            case_row(
                "GR-903",
                reply="Property 346 rents for 60,000 ETB per month.",
                expected_grounded=True,
            )
        ],
    )
    assert main(["--cases", str(failing), "--output", str(tmp_path / "bad.md")]) == 1
    assert "- **GR-903**" in (tmp_path / "bad.md").read_text(encoding="utf-8")


def test_evaluate_cases_supports_in_memory_custom_cases():
    case = GroundingEvalCase(
        id="CUSTOM-1",
        category="custom",
        reply="Property 346 is in Bole.",
        tool_results=tuple(search_tool_results([P346])),
        expected_grounded=True,
        expected_violations=(),
        why="Direct API test.",
    )
    evaluation = evaluate_cases([case], dataset_version="custom-version")

    assert evaluation.metrics.passed_cases == 1
    assert evaluation.category_coverage == {"custom": 1}
