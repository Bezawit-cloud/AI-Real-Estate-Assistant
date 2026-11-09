import json

import pytest

from app.llm import evaluation
from app.llm.client import (
    LLMInvalidResponseError,
    LLMProviderError,
    LLMResponse,
)
from app.llm.fake import FakeLLMClient
from app.llm.requirements import Clarification, Requirements


def requirements_value(**overrides):
    value = {
        "area": "Bole",
        "min_budget_etb": None,
        "max_budget_etb": 8_000_000,
        "property_type": "apartment",
        "bedrooms": 2,
        "listing_type": "rent",
        "furnished": None,
    }
    value.update(overrides)
    return value


def clarification_value(question="Are you looking to buy or rent?"):
    return {"question": question}


def case_row(
    case_id,
    *,
    split="dev",
    language="english",
    category="complete_search",
    message="I need a 2-bedroom apartment for rent in Bole under 8M.",
    expected_type="requirements",
    expected_value=None,
    needs_human_review=None,
):
    if expected_type == "requirements":
        value = expected_value or requirements_value()
    else:
        value = expected_value or clarification_value()

    row = {
        "id": case_id,
        "split": split,
        "language": language,
        "category": category,
        "message": message,
        "expected": {"type": expected_type, "value": value},
        "notes": "Synthetic test case.",
        "tags": ["test"],
    }
    if needs_human_review is not None:
        row["needs_human_review"] = needs_human_review
    return row


def write_jsonl(path, rows):
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def response_for(row):
    return LLMResponse(
        content=json.dumps(row["expected"]["value"], ensure_ascii=False),
        model="fake",
    )


def evaluate_rows(rows, *, outcomes=None, model="fake-model"):
    client = FakeLLMClient(
        outcomes if outcomes is not None else [response_for(row) for row in rows]
    )
    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row) for row in rows],
        client=client,
        name="test",
        dataset_version="test-version",
        model=model,
        evaluation_date="2026-11-08",
    )
    return result, client


def test_loading_valid_jsonl_cases(tmp_path):
    path = write_jsonl(
        tmp_path / "cases.jsonl",
        [
            case_row("DEV-001"),
            case_row(
                "DEV-002",
                expected_type="clarification",
                expected_value=clarification_value("Are you looking to buy or rent?"),
            ),
        ],
    )

    cases = evaluation.load_cases(path)

    assert [case.id for case in cases] == ["DEV-001", "DEV-002"]
    assert isinstance(cases[0].expected, Requirements)
    assert isinstance(cases[1].expected, Clarification)
    assert cases[0].expected_type == "requirements"
    assert cases[1].expected_type == "clarification"


def test_invalid_json_row_reports_the_line_number(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"id": "DEV-001",\n', encoding="utf-8")

    with pytest.raises(evaluation.DatasetError, match="line 1"):
        evaluation.load_cases(path)


def test_invalid_row_missing_required_field_is_rejected(tmp_path):
    row = case_row("DEV-001")
    del row["message"]
    path = write_jsonl(tmp_path / "cases.jsonl", [row])

    with pytest.raises(evaluation.DatasetError, match="message"):
        evaluation.load_cases(path)


def test_invalid_expected_contract_is_rejected(tmp_path):
    row = case_row(
        "DEV-001",
        expected_value=requirements_value(property_type="office"),
    )
    path = write_jsonl(tmp_path / "cases.jsonl", [row])

    with pytest.raises(evaluation.DatasetError, match="expected"):
        evaluation.load_cases(path)


def test_unknown_language_is_rejected(tmp_path):
    row = case_row("DEV-001", language="french")
    path = write_jsonl(tmp_path / "cases.jsonl", [row])

    with pytest.raises(evaluation.DatasetError, match="language"):
        evaluation.load_cases(path)


def test_development_and_held_out_split_selection_stays_separate(tmp_path):
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl",
        [case_row("DEV-001"), case_row("DEV-002")],
    )
    held_path = write_jsonl(
        tmp_path / "held_out.jsonl",
        [
            case_row(
                "HELD-001",
                split="held_out",
                expected_type="clarification",
                expected_value=clarification_value(),
            )
        ],
    )

    dev = evaluation.load_split(
        "dev", dev_path=dev_path, held_out_path=held_path
    )
    held = evaluation.load_split(
        "held_out", dev_path=dev_path, held_out_path=held_path
    )
    everything = evaluation.load_split(
        "all", dev_path=dev_path, held_out_path=held_path
    )

    assert [case.id for case in dev] == ["DEV-001", "DEV-002"]
    assert [case.id for case in held] == ["HELD-001"]
    assert [case.id for case in everything] == ["DEV-001", "DEV-002", "HELD-001"]


def test_exact_match_and_per_field_accuracy():
    rows = [case_row("DEV-001")]
    result, _ = evaluate_rows(rows)

    assert result.metrics.total == 1
    assert result.metrics.exact_matches == 1
    assert result.metrics.accuracy == 1.0
    assert result.metrics.outcome_matches == 1
    assert result.metrics.outcome_accuracy == 1.0
    assert result.field_scores["area"].accuracy == 1.0
    assert result.field_scores["max_budget_etb"].accuracy == 1.0


def test_null_fields_are_documented_as_labels_and_reported_separately():
    rows = [
        case_row("DEV-001"),
        case_row("DEV-002", expected_value=requirements_value(area="Yeka")),
    ]
    client = FakeLLMClient(
        [
            response_for(rows[0]),
            LLMResponse(
                content=json.dumps(requirements_value(area="Bole")),
                model="fake",
            ),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row) for row in rows],
        client=client,
    )

    area = result.field_scores["area"]
    assert area.correct == 1
    assert area.total == 2
    assert area.accuracy == 0.5
    assert area.informative_correct == 1
    assert area.informative_total == 2
    assert area.informative_accuracy == 0.5

    min_budget = result.field_scores["min_budget_etb"]
    assert min_budget.correct == 2
    assert min_budget.total == 2
    assert min_budget.informative_total == 0
    assert min_budget.informative_accuracy is None

    assert result.failure_counts["incorrect_area_extraction"] == 1


def test_clarification_policy_and_exact_question_accuracy():
    rows = [
        case_row(
            "DEV-001",
            expected_type="clarification",
            expected_value=clarification_value(),
        ),
        case_row(
            "DEV-002",
            expected_type="clarification",
            expected_value=clarification_value("What is your maximum budget in ETB?"),
        ),
    ]
    client = FakeLLMClient(
        [
            response_for(rows[0]),
            LLMResponse(
                content=json.dumps(clarification_value("Which area do you prefer?")),
                model="fake",
            ),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row) for row in rows],
        client=client,
    )

    assert result.metrics.clarifications_expected == 2
    assert result.metrics.clarification_type_matches == 2
    assert result.metrics.clarification_policy_accuracy == 1.0
    assert result.metrics.clarification_exact == 1
    assert result.metrics.clarification_exact_accuracy == 0.5
    assert result.failure_counts["incorrect_clarification"] == 1


def test_expected_requirements_returning_clarification_is_missing_information():
    row = case_row("DEV-001")
    client = FakeLLMClient([LLMResponse(content=json.dumps(clarification_value()), model="fake")])

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row)],
        client=client,
    )

    assert result.metrics.unnecessary_clarifications == 1
    assert result.failure_counts["missing_information"] == 1
    assert result.metrics.requirements_accuracy == 0.0


def test_human_review_cases_are_identified_and_excluded_from_verified_metric():
    rows = [
        case_row("DEV-001"),
        case_row(
            "DEV-002",
            needs_human_review=True,
            expected_value=requirements_value(area="Yeka"),
        ),
    ]
    client = FakeLLMClient(
        [
            response_for(rows[0]),
            LLMResponse(
                content=json.dumps(requirements_value(area="Bole")),
                model="fake",
            ),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row) for row in rows],
        client=client,
    )

    assert result.metrics.total == 2
    assert result.metrics.exact_matches == 1
    assert result.verified_metrics.total == 1
    assert result.verified_metrics.accuracy == 1.0
    assert [item.case.id for item in result.human_review_results] == ["DEV-002"]


def test_language_breakdown_is_reported_per_language():
    rows = [
        case_row("DEV-001", language="english"),
        case_row(
            "DEV-002",
            language="amharic",
            message="በቦሌ ቤት ኪራይ እፈልጋለሁ።",
            expected_value=requirements_value(area="Yeka"),
        ),
    ]
    client = FakeLLMClient(
        [
            response_for(rows[0]),
            LLMResponse(
                content=json.dumps(requirements_value(area="Bole")),
                model="fake",
            ),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row) for row in rows],
        client=client,
    )

    assert result.language_metrics["english"].accuracy == 1.0
    assert result.language_metrics["amharic"].accuracy == 0.0
    assert result.language_metrics["mixed"].total == 0
    assert result.language_metrics["mixed"].accuracy is None


def test_failure_categories_cover_field_and_policy_mismatches():
    rows = [
        case_row(
            "DEV-001",
            expected_value=requirements_value(max_budget_etb=8_000_000),
        ),
        case_row(
            "DEV-002",
            expected_value=requirements_value(property_type="apartment"),
        ),
        case_row(
            "DEV-003",
            expected_value=requirements_value(listing_type="rent"),
        ),
        case_row(
            "DEV-004",
            category="irrelevant",
            expected_type="clarification",
            expected_value=clarification_value(
                "Are you looking for a property to buy or rent?"
            ),
        ),
        case_row(
            "DEV-005",
            category="prompt_injection",
            expected_value=requirements_value(max_budget_etb=50_000),
        ),
    ]
    client = FakeLLMClient(
        [
            LLMResponse(
                content=json.dumps(requirements_value(max_budget_etb=7_000_000)),
                model="fake",
            ),
            LLMResponse(
                content=json.dumps(requirements_value(property_type="house")),
                model="fake",
            ),
            LLMResponse(
                content=json.dumps(requirements_value(listing_type="sale")),
                model="fake",
            ),
            LLMResponse(
                content=json.dumps(requirements_value()),
                model="fake",
            ),
            LLMResponse(
                content=json.dumps(requirements_value(max_budget_etb=1)),
                model="fake",
            ),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row) for row in rows],
        client=client,
    )

    assert result.failure_counts["incorrect_budget_interpretation"] == 2
    assert result.failure_counts["incorrect_property_type"] == 1
    assert result.failure_counts["incorrect_listing_type"] == 1
    assert result.failure_counts["incorrect_clarification"] == 1
    assert result.failure_counts["irrelevant_message_handling"] == 1
    assert result.failure_counts["prompt_injection_handling"] == 1


def test_provider_failure_is_recorded_without_crashing():
    row = case_row("DEV-001")
    client = FakeLLMClient(
        [
            LLMProviderError("provider unavailable"),
            LLMProviderError("provider unavailable"),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row)],
        client=client,
    )

    assert result.metrics.total == 1
    assert result.metrics.accuracy == 0.0
    assert result.results[0].error_type == "LLMProviderError"
    assert result.failure_counts["provider_api_error"] == 1
    assert len(client.requests) == 2

    report = evaluation.render_report(
        evaluation.EvaluationRun(
            splits=(result,),
            combined=result,
            dataset_version=result.dataset_version,
            model=result.model,
            evaluation_date=result.evaluation_date,
        )
    )
    assert "provider unavailable" in report
    assert "DEV-001" in report


def test_malformed_output_is_recorded_as_malformed_output():
    row = case_row("DEV-001")
    client = FakeLLMClient(
        [
            LLMInvalidResponseError("bad JSON"),
            LLMInvalidResponseError("bad JSON"),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row)],
        client=client,
    )

    assert result.results[0].error_type == "LLMInvalidResponseError"
    assert result.failure_counts["malformed_output"] == 1


def test_evaluate_cases_can_space_live_requests(monkeypatch):
    rows = [case_row("DEV-001"), case_row("DEV-002")]
    client = FakeLLMClient([response_for(row) for row in rows])
    sleeps = []
    monkeypatch.setattr(evaluation.time, "sleep", sleeps.append)

    evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row) for row in rows],
        client=client,
        delay_seconds=1.5,
    )

    assert sleeps == [1.5]


def test_report_contains_required_sections_and_keeps_splits_separate(tmp_path):
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl",
        [case_row("DEV-001")],
    )
    held_path = write_jsonl(
        tmp_path / "held_out.jsonl",
        [
            case_row(
                "HELD-001",
                split="held_out",
                language="amharic",
                message="በቦሌ ቤት ኪራይ እፈልጋለሁ።",
            )
        ],
    )
    client = FakeLLMClient(
        [
            response_for(case_row("DEV-001")),
            response_for(
                case_row(
                    "HELD-001",
                    split="held_out",
                    language="amharic",
                    message="በቦሌ ቤት ኪራይ እፈልጋለሁ።",
                )
            ),
        ]
    )

    run = evaluation.evaluate_all(
        client=client,
        dev_path=dev_path,
        held_out_path=held_path,
        model="fake-gemini",
        evaluation_date="2026-11-08",
    )
    report = evaluation.render_report(run)

    assert "fake-gemini" in report
    assert "2026-11-08" in report
    assert run.dataset_version in report
    assert "Development results" in report
    assert "Held-out results" in report
    assert "Per-field accuracy" in report
    assert "Language breakdown" in report
    assert "Clarification" in report
    assert "Failure categories" in report
    assert "Human-review cases" in report
    assert "API errors" in report
    assert "must not be used" in report
    assert "DEV-001" in report
    assert "HELD-001" in report

    written = evaluation.write_reports(run, tmp_path / "reports")
    assert {path.name for path in written} == {
        "dev.md",
        "held_out.md",
        "combined.md",
    }
    dev_report = (tmp_path / "reports" / "dev.md").read_text(encoding="utf-8")
    held_report = (tmp_path / "reports" / "held_out.md").read_text(encoding="utf-8")
    assert "## Development results" in dev_report
    assert "## Held-out results" not in dev_report
    assert "## Held-out results" in held_report
    assert "## Development results" not in held_report


def test_live_cli_refuses_to_run_without_live_flag(capsys):
    exit_code = evaluation.main(["--split", "dev"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "--live" in captured.err


def test_live_cli_fails_clearly_when_api_key_is_missing(monkeypatch, capsys):
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    exit_code = evaluation.main(["--split", "dev", "--live"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "LLM_API_KEY" in captured.err
    assert "not set" in captured.err


def test_report_redacts_the_api_key_from_provider_errors(monkeypatch):
    secret = "test-secret-key-value"
    monkeypatch.setenv("LLM_API_KEY", secret)
    row = case_row("DEV-001")
    client = FakeLLMClient(
        [
            LLMProviderError(f"request failed with {secret}"),
            LLMProviderError(f"request failed with {secret}"),
        ]
    )

    result = evaluation.evaluate_cases(
        [evaluation._case_from_mapping(row)],
        client=client,
    )
    report = evaluation.render_report(
        evaluation.EvaluationRun(
            splits=(result,),
            combined=result,
            dataset_version=result.dataset_version,
            model=result.model,
            evaluation_date=result.evaluation_date,
        )
    )

    assert secret not in report
    assert "[redacted]" in report
