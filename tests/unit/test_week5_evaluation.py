"""Dataset, loader, and report tests for the Week 5 evaluation cases."""

from __future__ import annotations

import json

import pytest

from app.week5_evaluation import (
    CASES_PATH,
    REQUIRED_CATEGORIES,
    DatasetError,
    Week5CaseResult,
    Week5Evaluation,
    _substitute_placeholders,
    load_cases,
    main,
    render_report,
)


def test_week5_dataset_has_at_least_twenty_five_unique_executable_cases():
    cases = load_cases()

    assert len(cases) >= 25
    assert len({case.id for case in cases}) == len(cases)
    assert all(case.id.startswith("W5-") for case in cases)
    for case in cases:
        assert case.description.strip()
        assert case.why.strip()
        assert case.steps
        assert case.assertions


def test_week5_dataset_covers_every_required_category():
    cases = load_cases()
    categories = {case.category for case in cases}

    assert REQUIRED_CATEGORIES <= categories
    for category in REQUIRED_CATEGORIES:
        assert any(case.category == category for case in cases)


def test_week5_jsonl_lines_parse_independently():
    lines = CASES_PATH.read_text(encoding="utf-8").splitlines()

    assert lines
    assert all(line.strip() for line in lines)
    for line in lines:
        payload = json.loads(line)
        assert isinstance(payload, dict)
        assert set(payload) == {
            "id",
            "category",
            "description",
            "why",
            "steps",
            "assertions",
        }


def test_week5_loader_rejects_duplicate_ids(tmp_path):
    payload = {
        "id": "W5-DUP",
        "category": "human_escalation",
        "description": "Duplicate case.",
        "why": "Loader validation.",
        "steps": [
            {
                "op": "turn",
                "conversation": "A",
                "message": "I need a human.",
                "llm": [],
            }
        ],
        "assertions": [
            {
                "type": "handoff_count",
                "conversation": "A",
                "equals": 1,
            }
        ],
    }
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(payload) + "\n" + json.dumps(payload) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="duplicate id"):
        load_cases(path)


def test_week5_loader_rejects_unsupported_assertions(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "W5-BAD",
                "category": "multi_turn_preference_updates",
                "description": "Bad assertion.",
                "why": "Loader validation.",
                "steps": [
                    {
                        "op": "turn",
                        "conversation": "A",
                        "message": "Hello",
                        "llm": [{"type": "text", "content": "Hi"}],
                    }
                ],
                "assertions": [{"type": "made_up_assertion"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="unsupported assertion type"):
        load_cases(path)


def test_week5_loader_rejects_unsupported_steps(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "W5-BAD",
                "category": "human_escalation",
                "description": "Bad step.",
                "why": "Loader validation.",
                "steps": [{"op": "delete_everything"}],
                "assertions": [
                    {
                        "type": "handoff_count",
                        "conversation": "A",
                        "equals": 0,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="unsupported step op"):
        load_cases(path)


def test_placeholder_substitution_handles_tuples_lists_and_exact_ints():
    replacements = {"{{property_id}}": 346}

    assert _substitute_placeholders("{{property_id}}", replacements) == 346
    assert _substitute_placeholders(
        (
            {"property_id": "{{property_id}}"},
            ["property {{property_id}}"],
        ),
        replacements,
    ) == (
        {"property_id": 346},
        ["property 346"],
    )


def test_render_report_includes_counts_and_failures():
    class FakeCase:
        def __init__(self, case_id, category, description):
            self.id = case_id
            self.category = category
            self.description = description

    evaluation = Week5Evaluation(
        cases_total=2,
        passed=1,
        failed=1,
        results=(
            Week5CaseResult(
                case=FakeCase("W5-1", "human_escalation", "Passing case."),
                passed=True,
                failures=(),
            ),
            Week5CaseResult(
                case=FakeCase(
                    "W5-2",
                    "consent_refused",
                    "Failing case.",
                ),
                passed=False,
                failures=("lead count: expected 0, got 1",),
            ),
        ),
    )

    assert evaluation.all_passed is False
    report = render_report(evaluation)
    assert "Cases: 2" in report
    assert "Passed: 1" in report
    assert "Failed: 1" in report
    assert "PASS W5-1 [human_escalation] Passing case." in report
    assert "FAIL W5-2 [consent_refused] Failing case." in report
    assert "lead count: expected 0, got 1" in report


def test_week5_cli_returns_failure_exit_code_for_failed_cases(
    monkeypatch,
    capsys,
):
    evaluation = Week5Evaluation(
        cases_total=1,
        passed=0,
        failed=1,
        results=(
            Week5CaseResult(
                case=type(
                    "Case",
                    (),
                    {
                        "id": "W5-X",
                        "category": "human_escalation",
                        "description": "Failed.",
                    },
                )(),
                passed=False,
                failures=("boom",),
            ),
        ),
    )
    monkeypatch.setattr(
        "app.week5_evaluation.load_cases",
        lambda path: [],
    )
    monkeypatch.setattr(
        "app.week5_evaluation.evaluate_cases",
        lambda cases, cases_path=None: evaluation,
    )

    assert main(["--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "cases_total": 1,
        "passed": 0,
        "failed": 1,
        "results": [
            {
                "id": "W5-X",
                "category": "human_escalation",
                "passed": False,
                "failures": ["boom"],
            }
        ],
    }
