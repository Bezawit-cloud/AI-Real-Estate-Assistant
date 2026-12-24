"""Offline report runner for the labeled Week 4 grounding dataset.

The grounding checker is deterministic, so this runner needs no provider,
network access, database access, or ``--live`` flag. It evaluates every case
in ``eval/cases/grounding.jsonl`` and reports passed/failed cases, claim status
counts, failure details, and category coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.grounding.checker import GroundingResult, check_grounding

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = PROJECT_ROOT / "eval" / "cases" / "grounding.jsonl"
VALID_STATUSES = frozenset({"supported", "contradicted", "unsupported"})


class DatasetError(ValueError):
    """A grounding JSONL row did not match the expected case contract."""


@dataclass(frozen=True)
class ExpectedViolation:
    field: str
    status: str
    property_id: int | None


@dataclass(frozen=True)
class GroundingEvalCase:
    id: str
    category: str
    reply: str
    tool_results: tuple[dict[str, Any], ...]
    expected_grounded: bool
    expected_violations: tuple[ExpectedViolation, ...]
    why: str


@dataclass(frozen=True)
class GroundingCaseOutcome:
    case: GroundingEvalCase
    result: GroundingResult
    passed: bool
    grounded_mismatch: bool
    violation_mismatch: bool

    @property
    def actual_violation_keys(self) -> tuple[tuple[str, str, int | None], ...]:
        return tuple(
            sorted(
                (claim.field, claim.status, claim.property_id)
                for claim in self.result.violations
            )
        )

    @property
    def expected_violation_keys(self) -> tuple[tuple[str, str, int | None], ...]:
        return tuple(
            sorted(
                (violation.field, violation.status, violation.property_id)
                for violation in self.case.expected_violations
            )
        )


@dataclass(frozen=True)
class GroundingMetrics:
    total_cases: int
    passed_cases: int
    failed_cases: int
    expected_grounded_cases: int
    expected_ungrounded_cases: int
    actual_grounded_cases: int
    supported_claims: int
    contradicted_claims: int
    unsupported_claims: int


@dataclass(frozen=True)
class GroundingEvaluation:
    cases_total: int
    results: tuple[GroundingCaseOutcome, ...]
    metrics: GroundingMetrics
    category_coverage: Mapping[str, int]
    category_passed: Mapping[str, int]
    failure_counts: Mapping[str, int]
    dataset_version: str

    @property
    def failed_results(self) -> tuple[GroundingCaseOutcome, ...]:
        return tuple(result for result in self.results if not result.passed)


def load_cases(path: str | Path = CASES_PATH) -> list[GroundingEvalCase]:
    """Load and validate the grounding JSONL dataset."""
    dataset_path = Path(path)
    try:
        raw_text = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"{dataset_path}: cannot read dataset: {exc}") from exc

    cases: list[GroundingEvalCase] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(raw_text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid JSON: {exc.msg}"
            ) from exc
        try:
            case = _case_from_mapping(payload)
        except (TypeError, ValueError) as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid case: {exc}"
            ) from exc
        if case.id in seen_ids:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: duplicate id {case.id!r}"
            )
        seen_ids.add(case.id)
        cases.append(case)

    if not cases:
        raise DatasetError(f"{dataset_path}: dataset has no cases")
    return cases


def evaluate_cases(
    cases: Sequence[GroundingEvalCase],
    *,
    dataset_version: str = "custom",
) -> GroundingEvaluation:
    """Run ``check_grounding`` on every case and aggregate the results."""
    outcomes: list[GroundingCaseOutcome] = []
    for case in cases:
        result = check_grounding(case.reply, case.tool_results)
        actual_keys = tuple(
            sorted(
                (claim.field, claim.status, claim.property_id)
                for claim in result.violations
            )
        )
        expected_keys = tuple(
            sorted(
                (violation.field, violation.status, violation.property_id)
                for violation in case.expected_violations
            )
        )
        grounded_mismatch = result.is_grounded is not case.expected_grounded
        violation_mismatch = actual_keys != expected_keys
        outcomes.append(
            GroundingCaseOutcome(
                case=case,
                result=result,
                passed=not grounded_mismatch and not violation_mismatch,
                grounded_mismatch=grounded_mismatch,
                violation_mismatch=violation_mismatch,
            )
        )

    category_coverage = Counter(outcome.case.category for outcome in outcomes)
    category_passed = Counter(
        outcome.case.category for outcome in outcomes if outcome.passed
    )
    failure_counts = {
        "grounded_status_mismatch": sum(
            outcome.grounded_mismatch for outcome in outcomes
        ),
        "violation_signature_mismatch": sum(
            outcome.violation_mismatch for outcome in outcomes
        ),
    }

    supported = sum(len(outcome.result.supported) for outcome in outcomes)
    contradicted = sum(len(outcome.result.contradicted) for outcome in outcomes)
    unsupported = sum(len(outcome.result.unsupported) for outcome in outcomes)

    return GroundingEvaluation(
        cases_total=len(cases),
        results=tuple(outcomes),
        metrics=GroundingMetrics(
            total_cases=len(outcomes),
            passed_cases=sum(outcome.passed for outcome in outcomes),
            failed_cases=sum(not outcome.passed for outcome in outcomes),
            expected_grounded_cases=sum(
                outcome.case.expected_grounded for outcome in outcomes
            ),
            expected_ungrounded_cases=sum(
                not outcome.case.expected_grounded for outcome in outcomes
            ),
            actual_grounded_cases=sum(
                outcome.result.is_grounded for outcome in outcomes
            ),
            supported_claims=supported,
            contradicted_claims=contradicted,
            unsupported_claims=unsupported,
        ),
        category_coverage=dict(sorted(category_coverage.items())),
        category_passed=dict(sorted(category_passed.items())),
        failure_counts=failure_counts,
        dataset_version=dataset_version,
    )


def evaluate_dataset(
    path: str | Path = CASES_PATH,
) -> GroundingEvaluation:
    """Load one dataset file and evaluate every case."""
    dataset_path = Path(path)
    raw_text = dataset_path.read_text(encoding="utf-8")
    version = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:12]
    return evaluate_cases(load_cases(dataset_path), dataset_version=version)


def render_report(evaluation: GroundingEvaluation) -> str:
    """Render a deterministic Markdown grounding report."""
    metrics = evaluation.metrics
    pass_rate = _format_rate(metrics.passed_cases, metrics.total_cases)
    lines = [
        "# Week 4 grounding evaluation",
        "",
        f"- Dataset version: {evaluation.dataset_version}",
        f"- Cases: {metrics.total_cases}",
        f"- Passed: {metrics.passed_cases}/{metrics.total_cases} ({pass_rate})",
        f"- Failed: {metrics.failed_cases}",
        "",
        (
            "This report is produced by the deterministic grounding checker. "
            "No LLM judge, database query, or network request is used."
        ),
        "",
        "## Claim status counts",
        "",
        "| Status | Claims |",
        "|---|---:|",
        f"| supported | {metrics.supported_claims} |",
        f"| contradicted | {metrics.contradicted_claims} |",
        f"| unsupported | {metrics.unsupported_claims} |",
        f"| **Total claims** | "
        f"{metrics.supported_claims + metrics.contradicted_claims + metrics.unsupported_claims} |",
        "",
        "## Case outcome counts",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Expected grounded cases | {metrics.expected_grounded_cases} |",
        f"| Expected ungrounded cases | {metrics.expected_ungrounded_cases} |",
        f"| Actual grounded cases | {metrics.actual_grounded_cases} |",
        f"| Passed cases | {metrics.passed_cases} |",
        f"| Failed cases | {metrics.failed_cases} |",
        f"| Grounded-status mismatches | "
        f"{evaluation.failure_counts['grounded_status_mismatch']} |",
        f"| Violation-signature mismatches | "
        f"{evaluation.failure_counts['violation_signature_mismatch']} |",
        "",
        "## Category coverage",
        "",
        "| Category | Cases | Passed | Failed | supported | contradicted | unsupported |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for category, count in evaluation.category_coverage.items():
        passed = evaluation.category_passed.get(category, 0)
        outcomes = [
            result for result in evaluation.results
            if result.case.category == category
        ]
        lines.append(
            f"| {category} | {count} | {passed} | {count - passed} | "
            f"{sum(len(item.result.supported) for item in outcomes)} | "
            f"{sum(len(item.result.contradicted) for item in outcomes)} | "
            f"{sum(len(item.result.unsupported) for item in outcomes)} |"
        )

    lines.extend(["", "## Failures", ""])
    if not evaluation.failed_results:
        lines.append("- None.")
    else:
        for item in evaluation.failed_results:
            differences: list[str] = []
            if item.grounded_mismatch:
                differences.append(
                    f"expected grounded={item.case.expected_grounded}, "
                    f"actual grounded={item.result.is_grounded}"
                )
            if item.violation_mismatch:
                differences.append(
                    f"expected violations={list(item.expected_violation_keys)}, "
                    f"actual violations={list(item.actual_violation_keys)}"
                )
            lines.append(
                f"- **{item.case.id}** ({item.case.category}): "
                f"{'; '.join(differences)}"
            )

    lines.extend(
        [
            "",
            "## Metric definitions",
            "",
            (
                "- **Passed case:** the actual `is_grounded` value matches the "
                "label and the sorted violation signature "
                "`(field, status, property_id)` matches exactly."
            ),
            (
                "- **Claim status counts:** counts of every claim emitted by the "
                "checker across all cases, including supported claims and "
                "violations."
            ),
            (
                "- **Category coverage:** number of cases and outcomes for every "
                "`category` value in the dataset."
            ),
            "",
            "## Reproducibility",
            "",
            "Run from the repository root:",
            "",
            "```bash",
            "uv run python -m app.grounding.evaluation --output eval/reports/grounding.md",
            "```",
            "",
            (
                f"This report was generated for dataset version "
                f"`{evaluation.dataset_version}`."
            ),
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the deterministic grounding checker on labeled cases."
    )
    parser.add_argument(
        "--cases",
        default=str(CASES_PATH),
        help="Path to the grounding JSONL dataset.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the Markdown report to this path. '-' or omitted prints to stdout.",
    )
    args = parser.parse_args(argv)

    try:
        evaluation = evaluate_dataset(args.cases)
    except DatasetError as exc:
        print(f"Could not evaluate grounding dataset: {exc}", file=sys.stderr)
        return 2

    report = render_report(evaluation)
    if args.output in (None, "-"):
        sys.stdout.write(report)
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        print(f"Wrote report to {output_path}")

    return 0 if evaluation.metrics.failed_cases == 0 else 1


def _case_from_mapping(payload: Any) -> GroundingEvalCase:
    if not isinstance(payload, dict):
        raise ValueError("row must be a JSON object")

    for field_name in ("id", "category", "reply", "why"):
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing or empty '{field_name}'")

    tool_results = payload.get("tool_results")
    if not isinstance(tool_results, list):
        raise ValueError("'tool_results' must be a list")
    if any(not isinstance(result, dict) for result in tool_results):
        raise ValueError("'tool_results' entries must be objects")

    expected = payload.get("expected")
    if not isinstance(expected, dict):
        raise ValueError("'expected' must be an object")
    if set(expected) != {"grounded", "violations"}:
        raise ValueError("'expected' must contain exactly 'grounded' and 'violations'")
    if not isinstance(expected["grounded"], bool):
        raise ValueError("'expected.grounded' must be a boolean")
    raw_violations = expected["violations"]
    if not isinstance(raw_violations, list):
        raise ValueError("'expected.violations' must be a list")

    violations = tuple(
        _violation_from_mapping(item) for item in raw_violations
    )
    if expected["grounded"] and violations:
        raise ValueError("grounded cases cannot list violations")
    if not expected["grounded"] and not violations:
        raise ValueError("ungrounded cases must list at least one violation")

    return GroundingEvalCase(
        id=payload["id"],
        category=payload["category"],
        reply=payload["reply"],
        tool_results=tuple(tool_results),
        expected_grounded=expected["grounded"],
        expected_violations=violations,
        why=payload["why"],
    )


def _violation_from_mapping(payload: Any) -> ExpectedViolation:
    if not isinstance(payload, dict):
        raise ValueError("expected violation must be an object")
    if set(payload) != {"field", "status", "property_id"}:
        raise ValueError(
            "expected violation must contain exactly 'field', 'status', 'property_id'"
        )
    field_name = payload["field"]
    status = payload["status"]
    property_id = payload["property_id"]
    if not isinstance(field_name, str) or not field_name.strip():
        raise ValueError("violation field must be a non-empty string")
    if status not in VALID_STATUSES or status == "supported":
        raise ValueError(f"unsupported violation status {status!r}")
    if property_id is not None and (
        isinstance(property_id, bool) or not isinstance(property_id, int)
    ):
        raise ValueError("violation property_id must be an integer or null")
    return ExpectedViolation(
        field=field_name,
        status=status,
        property_id=property_id,
    )


def _format_rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator / denominator:.1%}"


if __name__ == "__main__":
    raise SystemExit(main())
