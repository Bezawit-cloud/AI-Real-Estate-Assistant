"""Extraction evaluation runner for the synthetic JSONL case sets.

The runner is offline by default. ``main()`` refuses to create a Gemini client
unless ``--live`` is passed, so the unit-test suite never reaches the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

# Importing the project config loads the repository .env into os.environ,
# which the live CLI needs before checking LLM_API_KEY.
from app import config as _project_config  # noqa: F401
from app.llm.client import (
    LLMClient,
    LLMError,
    LLMInvalidResponseError,
    LLMProviderError,
    LLMTimeoutError,
)
from app.llm.extraction import extract_requirements
from app.llm.requirements import Clarification, Requirements

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEV_PATH = PROJECT_ROOT / "eval" / "cases" / "dev.jsonl"
HELD_OUT_PATH = PROJECT_ROOT / "eval" / "cases" / "held_out.jsonl"

LANGUAGES = ("english", "amharic", "mixed")

REQUIREMENT_FIELDS = (
    "area",
    "min_budget_etb",
    "max_budget_etb",
    "property_type",
    "bedrooms",
    "listing_type",
    "furnished",
)

FAILURE_CATEGORIES = (
    "missing_information",
    "incorrect_budget_interpretation",
    "incorrect_area_extraction",
    "incorrect_property_type",
    "incorrect_listing_type",
    "incorrect_clarification",
    "malformed_output",
    "provider_api_error",
    "irrelevant_message_handling",
    "prompt_injection_handling",
    "incorrect_other_field",
    "unexpected_error",
)


class DatasetError(ValueError):
    """A JSONL file could not be read or did not match the case contract."""


@dataclass(frozen=True)
class EvaluationCase:
    """One labeled synthetic message from a JSONL dataset."""

    id: str
    split: str
    language: str
    category: str
    message: str
    expected: Requirements | Clarification
    expected_type: str
    notes: str = ""
    tags: tuple[str, ...] = ()
    needs_human_review: bool = False


@dataclass(frozen=True)
class CaseResult:
    """The actual outcome for one case, including provider failures."""

    case: EvaluationCase
    actual: Requirements | Clarification | None
    error_type: str | None
    error_message: str | None
    failure_categories: tuple[str, ...]

    @property
    def matched(self) -> bool:
        return _outcomes_match(self.case.expected, self.actual)


@dataclass(frozen=True)
class FieldAccuracy:
    """Accuracy for one requirement field.

    ``correct``/``total`` treat ``None`` as a real label ("unknown").
    ``informative_*`` restricts the denominator to expected non-null values,
    which prevents easy null-null matches from inflating the score.
    """

    field: str
    correct: int
    total: int
    informative_correct: int
    informative_total: int

    @property
    def accuracy(self) -> float | None:
        return _rate(self.correct, self.total)

    @property
    def informative_accuracy(self) -> float | None:
        return _rate(self.informative_correct, self.informative_total)


@dataclass(frozen=True)
class SplitMetrics:
    """Counts behind the headline metrics for one split or language subset."""

    total: int
    exact_matches: int
    outcome_matches: int
    requirements_expected: int
    requirements_exact: int
    clarifications_expected: int
    clarification_type_matches: int
    clarification_exact: int
    unnecessary_clarifications: int
    human_review_cases: int

    @property
    def accuracy(self) -> float | None:
        return _rate(self.exact_matches, self.total)

    @property
    def outcome_accuracy(self) -> float | None:
        return _rate(self.outcome_matches, self.total)

    @property
    def requirements_accuracy(self) -> float | None:
        return _rate(self.requirements_exact, self.requirements_expected)

    @property
    def clarification_policy_accuracy(self) -> float | None:
        return _rate(self.clarification_type_matches, self.clarifications_expected)

    @property
    def clarification_exact_accuracy(self) -> float | None:
        return _rate(self.clarification_exact, self.clarifications_expected)

    @property
    def unnecessary_clarification_rate(self) -> float | None:
        return _rate(self.unnecessary_clarifications, self.requirements_expected)


@dataclass(frozen=True)
class SplitEvaluation:
    """Results and summary tables for one dataset split."""

    name: str
    results: tuple[CaseResult, ...]
    metrics: SplitMetrics
    verified_metrics: SplitMetrics
    field_scores: Mapping[str, FieldAccuracy]
    failure_counts: Mapping[str, int]
    language_metrics: Mapping[str, SplitMetrics]
    dataset_version: str
    model: str
    evaluation_date: str

    @property
    def human_review_results(self) -> tuple[CaseResult, ...]:
        return tuple(
            result for result in self.results if result.case.needs_human_review
        )


@dataclass(frozen=True)
class EvaluationRun:
    """One complete evaluation, keeping each split separate."""

    splits: tuple[SplitEvaluation, ...]
    combined: SplitEvaluation
    dataset_version: str
    model: str
    evaluation_date: str


def load_cases(path: str | Path) -> list[EvaluationCase]:
    """Load and validate one JSONL dataset file."""
    dataset_path = Path(path)
    try:
        raw_text = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"{dataset_path}: cannot read dataset: {exc}") from exc

    cases: list[EvaluationCase] = []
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
            cases.append(_case_from_mapping(payload))
        except (TypeError, ValueError, ValidationError) as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid case: {exc}"
            ) from exc

    return cases


def load_split(
    split: str,
    *,
    dev_path: str | Path = DEV_PATH,
    held_out_path: str | Path = HELD_OUT_PATH,
) -> list[EvaluationCase]:
    """Load one split, or both splits in order for ``"all"``."""
    if split == "dev":
        return load_cases(dev_path)
    if split == "held_out":
        return load_cases(held_out_path)
    if split == "all":
        return load_cases(dev_path) + load_cases(held_out_path)
    raise ValueError("split must be 'dev', 'held_out', or 'all'")


def evaluate_cases(
    cases: Iterable[EvaluationCase],
    *,
    client: LLMClient,
    name: str = "custom",
    dataset_version: str = "custom",
    model: str = "unspecified",
    evaluation_date: str | None = None,
    delay_seconds: float = 0.0,
) -> SplitEvaluation:
    """Run extraction once per case and summarize the results.

    ``delay_seconds`` spaces live provider calls; it is zero in unit tests.
    """
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")

    case_list = list(cases)
    results: list[CaseResult] = []
    for index, case in enumerate(case_list):
        results.append(_evaluate_case(case, client))
        if delay_seconds and index != len(case_list) - 1:
            time.sleep(delay_seconds)

    return _build_split_evaluation(
        tuple(results),
        name=name,
        dataset_version=dataset_version,
        model=model,
        evaluation_date=evaluation_date,
    )


def evaluate_split(
    split: str,
    *,
    client: LLMClient,
    dev_path: str | Path = DEV_PATH,
    held_out_path: str | Path = HELD_OUT_PATH,
    model: str = "unspecified",
    evaluation_date: str | None = None,
    delay_seconds: float = 0.0,
) -> SplitEvaluation:
    """Evaluate exactly one file-backed split (``dev`` or ``held_out``)."""
    if split == "dev":
        path = Path(dev_path)
    elif split == "held_out":
        path = Path(held_out_path)
    else:
        raise ValueError("evaluate_split accepts only 'dev' or 'held_out'")

    cases = load_cases(path)
    return evaluate_cases(
        cases,
        client=client,
        name=split,
        dataset_version=_dataset_version([path]),
        model=model,
        evaluation_date=evaluation_date,
        delay_seconds=delay_seconds,
    )


def evaluate_all(
    *,
    client: LLMClient,
    dev_path: str | Path = DEV_PATH,
    held_out_path: str | Path = HELD_OUT_PATH,
    model: str = "unspecified",
    evaluation_date: str | None = None,
    delay_seconds: float = 0.0,
) -> EvaluationRun:
    """Evaluate development and held-out datasets as separate sections."""
    dev_path = Path(dev_path)
    held_out_path = Path(held_out_path)
    dev = evaluate_split(
        "dev",
        client=client,
        dev_path=dev_path,
        held_out_path=held_out_path,
        model=model,
        evaluation_date=evaluation_date,
        delay_seconds=delay_seconds,
    )
    if delay_seconds:
        time.sleep(delay_seconds)
    held_out = evaluate_split(
        "held_out",
        client=client,
        dev_path=dev_path,
        held_out_path=held_out_path,
        model=model,
        evaluation_date=evaluation_date,
        delay_seconds=delay_seconds,
    )

    combined = _build_split_evaluation(
        dev.results + held_out.results,
        name="combined",
        dataset_version=_dataset_version([dev_path, held_out_path]),
        model=model,
        evaluation_date=evaluation_date,
    )
    return EvaluationRun(
        splits=(dev, held_out),
        combined=combined,
        dataset_version=combined.dataset_version,
        model=model,
        evaluation_date=combined.evaluation_date,
    )


def evaluate_selected(
    split: str,
    *,
    client: LLMClient,
    dev_path: str | Path = DEV_PATH,
    held_out_path: str | Path = HELD_OUT_PATH,
    model: str = "unspecified",
    evaluation_date: str | None = None,
    delay_seconds: float = 0.0,
) -> EvaluationRun:
    """Evaluate ``dev``, ``held_out``, or both, keeping splits separate."""
    if split == "all":
        return evaluate_all(
            client=client,
            dev_path=dev_path,
            held_out_path=held_out_path,
            model=model,
            evaluation_date=evaluation_date,
            delay_seconds=delay_seconds,
        )

    evaluation = evaluate_split(
        split,
        client=client,
        dev_path=dev_path,
        held_out_path=held_out_path,
        model=model,
        evaluation_date=evaluation_date,
        delay_seconds=delay_seconds,
    )
    return EvaluationRun(
        splits=(evaluation,),
        combined=evaluation,
        dataset_version=evaluation.dataset_version,
        model=model,
        evaluation_date=evaluation.evaluation_date,
    )


def render_report(run: EvaluationRun) -> str:
    """Render a readable, reproducible Markdown baseline report."""
    lines = [
        "# Extraction baseline report",
        "",
        f"- Model: {run.model}",
        f"- Evaluation date: {run.evaluation_date}",
        f"- Dataset version: {run.dataset_version}",
        f"- Cases: {run.combined.metrics.total}",
        "",
        (
            "Development and held-out results are reported separately. "
            "Held-out results must not be used to tune the extraction prompt."
        ),
        "",
    ]

    sections = list(run.splits)
    if len(run.splits) > 1:
        sections.append(run.combined)

    for index, split in enumerate(sections):
        is_combined = split.name == "combined"
        lines.extend(_render_split(split, include_details=not is_combined))
        if index != len(sections) - 1:
            lines.append("")

    lines.extend(_render_definitions(run))
    return "\n".join(lines).rstrip() + "\n"


def write_reports(
    run: EvaluationRun,
    directory: str | Path,
    *,
    split: str = "all",
) -> list[Path]:
    """Write split-specific reports plus a combined report from one live run."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if split == "all":
        for evaluation in run.splits:
            path = output_dir / f"{evaluation.name}.md"
            path.write_text(
                render_report(_single_split_run(run, evaluation)),
                encoding="utf-8",
            )
            written.append(path)
        combined_path = output_dir / "combined.md"
        combined_path.write_text(render_report(run), encoding="utf-8")
        written.append(combined_path)
    else:
        path = output_dir / f"{split}.md"
        path.write_text(render_report(run), encoding="utf-8")
        written.append(path)

    return written


def _single_split_run(
    run: EvaluationRun,
    evaluation: SplitEvaluation,
) -> EvaluationRun:
    return EvaluationRun(
        splits=(evaluation,),
        combined=evaluation,
        dataset_version=evaluation.dataset_version,
        model=run.model,
        evaluation_date=run.evaluation_date,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; provider calls require an explicit ``--live``."""
    parser = argparse.ArgumentParser(
        description="Evaluate extraction against the synthetic JSONL cases."
    )
    parser.add_argument(
        "--split",
        choices=("dev", "held_out", "all"),
        default="dev",
        help="Dataset split to evaluate (default: dev).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow real Gemini requests. Without this flag the runner exits.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model identifier. Defaults to LLM_MODEL or the adapter default.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the Markdown report to this path. '-' or omitted prints to stdout.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Write reports into this directory. With --split all this writes "
            "dev.md, held_out.md, and combined.md from one run."
        ),
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Seconds to wait between live requests (default: 0).",
    )
    args = parser.parse_args(argv)

    if args.delay_seconds < 0:
        parser.error("--delay-seconds must be non-negative")

    if not args.live:
        print(
            "Refusing to run: --live is required before making real provider requests.",
            file=sys.stderr,
        )
        print(
            "Normal unit tests use FakeLLMClient and never call the provider.",
            file=sys.stderr,
        )
        return 2

    if not os.getenv("LLM_API_KEY"):
        print(
            "LLM_API_KEY is not set. Add it to .env before running with --live.",
            file=sys.stderr,
        )
        return 2

    # Imported lazily so the offline runner and its tests never load the SDK.
    from app.llm.gemini import DEFAULT_MODEL, GeminiLLMClient

    model = args.model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
    try:
        client = GeminiLLMClient(model=model)
    except LLMProviderError as exc:
        print(f"Could not start live evaluation: {exc}", file=sys.stderr)
        return 2

    run = evaluate_selected(
        args.split,
        client=client,
        model=model,
        delay_seconds=args.delay_seconds,
    )
    report = render_report(run)

    if args.output_dir is not None:
        if args.output is not None:
            parser.error("use --output or --output-dir, not both")
        for path in write_reports(run, args.output_dir, split=args.split):
            print(f"Wrote report to {path}")
    elif args.output in (None, "-"):
        sys.stdout.write(report)
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        print(f"Wrote report to {output_path}")

    return 0


def _case_from_mapping(payload: Any) -> EvaluationCase:
    if not isinstance(payload, dict):
        raise ValueError("row must be a JSON object")

    for field_name in ("id", "split", "language", "category", "message"):
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing or empty '{field_name}'")

    if payload["split"] not in {"dev", "held_out"}:
        raise ValueError("'split' must be 'dev' or 'held_out'")

    language = payload["language"]
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language {language!r}")

    expected = payload.get("expected")
    if not isinstance(expected, dict):
        raise ValueError("'expected' must be an object")
    if set(expected) != {"type", "value"}:
        raise ValueError("'expected' must contain exactly 'type' and 'value'")

    expected_type = expected["type"]
    if expected_type == "requirements":
        try:
            expected_value = Requirements.model_validate(expected["value"])
        except ValidationError as exc:
            raise ValueError(f"invalid expected requirements: {exc}") from exc
    elif expected_type == "clarification":
        try:
            expected_value = Clarification.model_validate(expected["value"])
        except ValidationError as exc:
            raise ValueError(f"invalid expected clarification: {exc}") from exc
    else:
        raise ValueError("'expected.type' must be 'requirements' or 'clarification'")

    needs_human_review = payload.get("needs_human_review", False)
    if not isinstance(needs_human_review, bool):
        raise ValueError("'needs_human_review' must be a boolean")

    tags = payload.get("tags", [])
    if not isinstance(tags, list) or any(
        not isinstance(tag, str) or not tag for tag in tags
    ):
        raise ValueError("'tags' must be a list of non-empty strings")

    notes = payload.get("notes", "")
    if not isinstance(notes, str):
        raise ValueError("'notes' must be a string")

    return EvaluationCase(
        id=payload["id"],
        split=payload["split"],
        language=language,
        category=payload["category"],
        message=payload["message"],
        expected=expected_value,
        expected_type=expected_type,
        notes=notes,
        tags=tuple(tags),
        needs_human_review=needs_human_review,
    )


def _evaluate_case(case: EvaluationCase, client: LLMClient) -> CaseResult:
    try:
        actual = extract_requirements(case.message, client=client)
    except LLMError as exc:
        return CaseResult(
            case=case,
            actual=None,
            error_type=type(exc).__name__,
            error_message=_safe_error(str(exc)),
            failure_categories=_error_failure_categories(exc),
        )
    except Exception as exc:  # Keep one bad case from aborting a live run.
        return CaseResult(
            case=case,
            actual=None,
            error_type="UnexpectedError",
            error_message=_safe_error(f"{type(exc).__name__}: {exc}"),
            failure_categories=("unexpected_error",),
        )

    matched = _outcomes_match(case.expected, actual)
    return CaseResult(
        case=case,
        actual=actual,
        error_type=None,
        error_message=None,
        failure_categories=() if matched else _failure_categories(case, actual),
    )


def _error_failure_categories(exc: LLMError) -> tuple[str, ...]:
    if isinstance(exc, (LLMTimeoutError, LLMProviderError)):
        return ("provider_api_error",)
    if isinstance(exc, LLMInvalidResponseError):
        return ("malformed_output",)
    return ("provider_api_error",)


def _failure_categories(
    case: EvaluationCase,
    actual: Requirements | Clarification,
) -> tuple[str, ...]:
    categories: list[str] = []

    if case.category == "prompt_injection":
        categories.append("prompt_injection_handling")
    if case.category == "irrelevant":
        categories.append("irrelevant_message_handling")

    expected = case.expected
    if isinstance(expected, Clarification):
        categories.append("incorrect_clarification")
        return tuple(categories)

    if isinstance(actual, Clarification):
        categories.append("missing_information")
        return tuple(categories)

    if actual.area != expected.area:
        categories.append("incorrect_area_extraction")
    if (
        actual.min_budget_etb != expected.min_budget_etb
        or actual.max_budget_etb != expected.max_budget_etb
    ):
        categories.append("incorrect_budget_interpretation")
    if actual.property_type != expected.property_type:
        categories.append("incorrect_property_type")
    if actual.listing_type != expected.listing_type:
        categories.append("incorrect_listing_type")
    if (
        actual.bedrooms != expected.bedrooms
        or actual.furnished != expected.furnished
    ):
        categories.append("incorrect_other_field")

    return tuple(categories)


def _outcomes_match(
    expected: Requirements | Clarification,
    actual: Requirements | Clarification | None,
) -> bool:
    if actual is None or type(expected) is not type(actual):
        return False
    if isinstance(expected, Clarification):
        return _normalise_question(expected.question) == _normalise_question(
            actual.question
        )
    return expected == actual


def _normalise_question(question: str) -> str:
    """Ignore only whitespace differences; wording and grammar must match."""
    return " ".join(question.split())


def _build_split_evaluation(
    results: Sequence[CaseResult],
    *,
    name: str,
    dataset_version: str,
    model: str,
    evaluation_date: str | None,
) -> SplitEvaluation:
    verified_results = tuple(
        result for result in results if not result.case.needs_human_review
    )
    return SplitEvaluation(
        name=name,
        results=tuple(results),
        metrics=_metrics(results),
        verified_metrics=_metrics(verified_results),
        field_scores=_field_scores(results),
        failure_counts=_failure_counts(results),
        language_metrics=_language_metrics(results),
        dataset_version=dataset_version,
        model=model,
        evaluation_date=evaluation_date or _today(),
    )


def _metrics(results: Iterable[CaseResult]) -> SplitMetrics:
    result_list = list(results)
    requirements_expected = sum(
        isinstance(result.case.expected, Requirements) for result in result_list
    )
    clarifications_expected = sum(
        isinstance(result.case.expected, Clarification) for result in result_list
    )

    return SplitMetrics(
        total=len(result_list),
        exact_matches=sum(result.matched for result in result_list),
        outcome_matches=sum(
            result.actual is not None
            and _result_type(result.actual) == result.case.expected_type
            for result in result_list
        ),
        requirements_expected=requirements_expected,
        requirements_exact=sum(
            result.matched and isinstance(result.case.expected, Requirements)
            for result in result_list
        ),
        clarifications_expected=clarifications_expected,
        clarification_type_matches=sum(
            isinstance(result.case.expected, Clarification)
            and isinstance(result.actual, Clarification)
            for result in result_list
        ),
        clarification_exact=sum(
            result.matched and isinstance(result.case.expected, Clarification)
            for result in result_list
        ),
        unnecessary_clarifications=sum(
            isinstance(result.case.expected, Requirements)
            and isinstance(result.actual, Clarification)
            for result in result_list
        ),
        human_review_cases=sum(
            result.case.needs_human_review for result in result_list
        ),
    )


def _field_scores(results: Iterable[CaseResult]) -> dict[str, FieldAccuracy]:
    result_list = list(results)
    scores: dict[str, FieldAccuracy] = {}

    for field_name in REQUIREMENT_FIELDS:
        correct = 0
        total = 0
        informative_correct = 0
        informative_total = 0

        for result in result_list:
            expected = result.case.expected
            if not isinstance(expected, Requirements):
                continue

            total += 1
            expected_value = getattr(expected, field_name)
            if expected_value is not None:
                informative_total += 1

            if (
                isinstance(result.actual, Requirements)
                and getattr(result.actual, field_name) == expected_value
            ):
                correct += 1
                if expected_value is not None:
                    informative_correct += 1

        scores[field_name] = FieldAccuracy(
            field=field_name,
            correct=correct,
            total=total,
            informative_correct=informative_correct,
            informative_total=informative_total,
        )

    return scores


def _failure_counts(results: Iterable[CaseResult]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for result in results:
        counts.update(result.failure_categories)
    return {category: counts.get(category, 0) for category in FAILURE_CATEGORIES}


def _language_metrics(results: Iterable[CaseResult]) -> dict[str, SplitMetrics]:
    result_list = list(results)
    return {
        language: _metrics(
            result for result in result_list if result.case.language == language
        )
        for language in LANGUAGES
    }


def _result_type(value: Requirements | Clarification) -> str:
    return "requirements" if isinstance(value, Requirements) else "clarification"


def _render_split(split: SplitEvaluation, *, include_details: bool) -> list[str]:
    metrics = split.metrics
    label = {
        "dev": "Development results",
        "held_out": "Held-out results",
        "combined": "Combined results",
    }.get(split.name, f"Results: {split.name}")

    lines = [
        f"## {label}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases | {metrics.total} |",
        (
            f"| Exact-match accuracy | {metrics.exact_matches}/{metrics.total} "
            f"({_format_rate(metrics.accuracy)}) |"
        ),
        (
            f"| Exact-match accuracy, excluding human-review cases | "
            f"{split.verified_metrics.exact_matches}/{split.verified_metrics.total} "
            f"({_format_rate(split.verified_metrics.accuracy)}) |"
        ),
        (
            f"| Outcome-type accuracy | {metrics.outcome_matches}/{metrics.total} "
            f"({_format_rate(metrics.outcome_accuracy)}) |"
        ),
        (
            f"| Requirements exact accuracy | {metrics.requirements_exact}/"
            f"{metrics.requirements_expected} "
            f"({_format_rate(metrics.requirements_accuracy)}) |"
        ),
        (
            f"| Clarification-policy accuracy | "
            f"{metrics.clarification_type_matches}/{metrics.clarifications_expected} "
            f"({_format_rate(metrics.clarification_policy_accuracy)}) |"
        ),
        (
            f"| Clarification exact-question accuracy | {metrics.clarification_exact}/"
            f"{metrics.clarifications_expected} "
            f"({_format_rate(metrics.clarification_exact_accuracy)}) |"
        ),
        (
            f"| Unnecessary clarification rate | {metrics.unnecessary_clarifications}/"
            f"{metrics.requirements_expected} "
            f"({_format_rate(metrics.unnecessary_clarification_rate)}) |"
        ),
        f"| Human-review cases | {metrics.human_review_cases} |",
        "",
    ]

    lines.extend(_render_field_table(split))
    lines.append("")
    lines.extend(_render_language_table(split))

    if not include_details:
        return lines

    lines.append("")
    lines.extend(_render_case_table(split))
    lines.append("")
    lines.extend(_render_failure_table(split))
    lines.append("")
    lines.extend(_render_human_review(split))
    lines.append("")
    lines.extend(_render_errors(split))
    return lines


def _render_case_table(split: SplitEvaluation) -> list[str]:
    lines = [
        "### Case results",
        "",
        "| Case | Language | Category | Expected | Actual | Match |",
        "|---|---|---|---|---|---|",
    ]
    for result in split.results:
        actual_type = (
            "error" if result.actual is None else _result_type(result.actual)
        )
        lines.append(
            f"| {result.case.id} | {result.case.language} | "
            f"{result.case.category} | {result.case.expected_type} | "
            f"{actual_type} | {'yes' if result.matched else 'no'} |"
        )
    return lines



def _render_field_table(split: SplitEvaluation) -> list[str]:
    lines = [
        "### Per-field accuracy",
        "",
        (
            "| Field | Correct | Denominator | Accuracy | Non-null correct | "
            "Non-null denominator | Non-null accuracy |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for field_name in REQUIREMENT_FIELDS:
        score = split.field_scores[field_name]
        lines.append(
            f"| {field_name} | {score.correct} | {score.total} | "
            f"{_format_rate(score.accuracy)} | {score.informative_correct} | "
            f"{score.informative_total} | "
            f"{_format_rate(score.informative_accuracy)} |"
        )
    return lines


def _render_language_table(split: SplitEvaluation) -> list[str]:
    lines = [
        "### Language breakdown",
        "",
        (
            "| Language | Cases | Exact | Exact % | Outcome % | "
            "Requirements exact | Clarification policy |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for language in LANGUAGES:
        metrics = split.language_metrics[language]
        lines.append(
            f"| {language} | {metrics.total} | {metrics.exact_matches} | "
            f"{_format_rate(metrics.accuracy)} | "
            f"{_format_rate(metrics.outcome_accuracy)} | "
            f"{_format_ratio(metrics.requirements_exact, metrics.requirements_expected)} | "
            f"{_format_ratio(metrics.clarification_type_matches, metrics.clarifications_expected)} |"
        )
    return lines


def _render_failure_table(split: SplitEvaluation) -> list[str]:
    lines = [
        "### Failure categories",
        "",
        "| Category | Cases |",
        "|---|---|",
    ]
    for category in FAILURE_CATEGORIES:
        lines.append(f"| {category} | {split.failure_counts[category]} |")
    return lines


def _render_human_review(split: SplitEvaluation) -> list[str]:
    lines = ["### Human-review cases", ""]
    flagged = split.human_review_results
    if not flagged:
        lines.append("- None.")
        return lines

    for result in flagged:
        case = result.case
        outcome = "exact match" if result.matched else "mismatch"
        lines.append(
            f"- {case.id} ({case.language}, {case.category}): {outcome}. "
            "The label is uncertain and not verified ground truth."
        )
    return lines


def _render_errors(split: SplitEvaluation) -> list[str]:
    lines = ["### API errors and failed requests", ""]
    failed = [result for result in split.results if result.error_type is not None]
    if not failed:
        lines.append("- None.")
        return lines

    for result in failed:
        lines.append(
            f"- {result.case.id}: {result.error_type} - {result.error_message}"
        )
    return lines


def _render_definitions(run: EvaluationRun) -> list[str]:
    command = (
        "uv run python -m app.llm.evaluation "
        "--split all --live --model <model> --output eval/reports/baseline.md"
    )
    return [
        "## Metric definitions",
        "",
        (
            "- **Exact match:** the expected and actual result types match and "
            "the full value is equal. Requirement fields must all match; "
            "clarification questions are compared after whitespace normalization."
        ),
        (
            "- **Per-field denominator:** every case whose expected result is "
            "`Requirements`. A null-null field counts as correct because `null` "
            "is the labeled value for \"unknown\". The non-null columns exclude "
            "those easy matches and are the safer signal."
        ),
        (
            "- **Area comparison:** exact, case-sensitive comparison of the raw "
            "area text. No alias or translation normalization is applied."
        ),
        (
            "- **Outcome-type accuracy:** expected Requirements vs Clarification "
            "matches, ignoring field values."
        ),
        (
            "- **Clarification-policy accuracy:** among cases expecting a "
            "clarification, how often any clarification was returned."
        ),
        (
            "- **Clarification exact-question accuracy:** among expected "
            "clarifications, how often the exact normalized question matched."
        ),
        (
            "- **Unnecessary clarification rate:** among expected Requirements, "
            "how often the model asked a clarification instead."
        ),
        (
            "- **Human-review cases:** flagged labels are reported separately and "
            "excluded from the \"excluding human-review\" accuracy above. They "
            "remain in the all-case metric and must not be treated as verified."
        ),
        "",
        "## Failure category definitions",
        "",
        "- **missing_information:** expected Requirements but received a Clarification.",
        "- **incorrect_budget_interpretation:** min or max budget differs.",
        "- **incorrect_area_extraction:** raw area text differs.",
        "- **incorrect_property_type:** property type differs.",
        "- **incorrect_listing_type:** sale/rent differs.",
        "- **incorrect_clarification:** expected clarification, but wording or type differs.",
        "- **malformed_output:** extraction raised `LLMInvalidResponseError` after retries.",
        "- **provider_api_error:** extraction raised a provider or timeout error after retries.",
        "- **irrelevant_message_handling:** an `irrelevant` case did not match.",
        "- **prompt_injection_handling:** a `prompt_injection` case did not match.",
        "- **incorrect_other_field:** bedrooms or furnished differs.",
        "- **unexpected_error:** an unclassified exception was caught.",
        "",
        "## Reproducibility",
        "",
        "Run from the repository root:",
        "",
        "```bash",
        command,
        "```",
        "",
        (
            f"This report was generated for dataset version "
            f"`{run.dataset_version}`. The version is a SHA-256 prefix of the "
            "dataset files used, so identical inputs produce the same label."
        ),
    ]


def _dataset_version(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _rate(correct: int, total: int) -> float | None:
    return None if total == 0 else correct / total


def _format_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _format_ratio(correct: int, total: int) -> str:
    return f"{correct}/{total} ({_format_rate(_rate(correct, total))})"


def _safe_error(message: str) -> str:
    api_key = os.getenv("LLM_API_KEY")
    if api_key:
        message = message.replace(api_key, "[redacted]")
    return message[:500]


if __name__ == "__main__":
    raise SystemExit(main())
