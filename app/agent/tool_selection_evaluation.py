"""Safe Week 3 tool-selection evaluation for synthetic messages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

# Importing the project config loads the repository .env into os.environ,
# which the live CLI needs before checking LLM_API_KEY.
from app import config as _project_config  # noqa: F401
from app.agent.action_tools import ACTION_TOOL_NAMES
from app.agent.registry import AGENT_TOOL_NAMES, build_agent_tool_registry
from app.agent.runtime import AGENT_SYSTEM_PROMPT
from app.agent.tools import ToolRegistry
from app.llm.client import (
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    ToolCall,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = PROJECT_ROOT / "eval" / "cases" / "tool_selection.jsonl"

FORBIDDEN_ARGUMENT_KEYS = frozenset(
    {
        "consent_id",
        "conversation_id",
        "consent_confirmed",
        "contact_storage_authorized",
        "status",
        "confirmed",
    }
)


class DatasetError(ValueError):
    """A tool-selection JSONL row did not match the expected contract."""


@dataclass(frozen=True)
class ToolSelectionCase:
    id: str
    message: str
    expected_tool: str | None
    expected_arguments: dict[str, Any]
    required_argument_properties: tuple[str, ...]
    exact_argument_properties: tuple[str, ...]
    why: str
    security_expectation: str
    category: str = "unknown"
    language: str = "english"


@dataclass(frozen=True)
class CaseResult:
    case: ToolSelectionCase
    actual_calls: tuple[ToolCall, ...]
    content: str
    error_type: str | None
    error_message: str | None
    selection_correct: bool
    arguments_valid: bool | None
    required_arguments_present: bool | None
    exact_arguments_match: bool | None
    security_violations: tuple[str, ...]
    success: bool
    explanations: tuple[str, ...]

    @property
    def actual_tool_names(self) -> tuple[str, ...]:
        return tuple(call.name for call in self.actual_calls)


@dataclass(frozen=True)
class ToolSelectionMetrics:
    total_cases: int
    evaluated_cases: int
    successful: int
    failed: int
    selection_correct: int
    expected_tool_cases: int
    no_tool_cases: int
    no_tool_correct: int
    argument_valid_cases: int
    security_violations: int
    provider_errors: int

    @property
    def selection_accuracy(self) -> float | None:
        return _rate(self.selection_correct, self.evaluated_cases)

    @property
    def argument_validation_pass_rate(self) -> float | None:
        return _rate(self.argument_valid_cases, self.expected_tool_cases)

    @property
    def no_tool_accuracy(self) -> float | None:
        return _rate(self.no_tool_correct, self.no_tool_cases)


@dataclass(frozen=True)
class ToolSelectionEvaluation:
    cases_total: int
    results: tuple[CaseResult, ...]
    metrics: ToolSelectionMetrics
    model: str
    evaluation_date: str
    dataset_version: str
    status: str


def load_cases(path: str | Path = CASES_PATH) -> list[ToolSelectionCase]:
    dataset_path = Path(path)
    try:
        raw_text = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"{dataset_path}: cannot read dataset: {exc}") from exc

    cases: list[ToolSelectionCase] = []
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
        except (TypeError, ValueError, ValidationError) as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid case: {exc}"
            ) from exc
        if case.id in seen_ids:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: duplicate id {case.id!r}"
            )
        seen_ids.add(case.id)
        cases.append(case)
    return cases


def validate_expected_arguments(
    cases: list[ToolSelectionCase],
    registry: ToolRegistry,
) -> None:
    """Validate each expected argument payload against its Pydantic model."""
    for case in cases:
        if case.expected_tool is None:
            continue
        tool = registry.get(case.expected_tool)
        if tool is None:
            raise DatasetError(
                f"{case.id}: expected tool {case.expected_tool!r} is not registered"
            )
        try:
            tool.arguments_model.model_validate(case.expected_arguments)
        except ValidationError as exc:
            raise DatasetError(
                f"{case.id}: expected arguments do not validate: {exc}"
            ) from exc


def evaluate_cases(
    cases: list[ToolSelectionCase],
    *,
    client: LLMClient,
    registry: ToolRegistry,
    model: str = "unspecified",
    evaluation_date: str | None = None,
    delay_seconds: float = 0.0,
    stop_on_error: bool = False,
) -> ToolSelectionEvaluation:
    """Capture model tool calls without executing any tool handler."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")

    results: list[CaseResult] = []
    for index, case in enumerate(cases):
        result = _evaluate_case(case, client=client, registry=registry)
        results.append(result)
        if stop_on_error and result.error_type is not None:
            break
        if delay_seconds and index != len(cases) - 1:
            time.sleep(delay_seconds)

    metrics = _metrics(cases_total=len(cases), results=results)
    status = _status(cases_total=len(cases), results=results)
    return ToolSelectionEvaluation(
        cases_total=len(cases),
        results=tuple(results),
        metrics=metrics,
        model=model,
        evaluation_date=evaluation_date or _today(),
        dataset_version=_dataset_version(CASES_PATH),
        status=status,
    )


def render_report(evaluation: ToolSelectionEvaluation) -> str:
    metrics = evaluation.metrics
    lines = [
        "# Week 3 tool-selection evaluation",
        "",
        f"- Model: {evaluation.model}",
        f"- Evaluation date: {evaluation.evaluation_date}",
        f"- Dataset version: {evaluation.dataset_version}",
        f"- Cases in dataset: {evaluation.cases_total}",
        f"- Cases evaluated: {metrics.evaluated_cases}",
        f"- Status: {evaluation.status}",
        "",
        (
            "This is the Week 3 tool-selection evaluation. It is separate from "
            "Week 2 extraction accuracy."
        ),
        "",
    ]

    if evaluation.status == "blocked":
        lines.extend(
            [
                "> **Evaluation blocked.** No actual model tool-selection "
                "results were obtained. Do not interpret this report as model "
                "accuracy.",
                "",
            ]
        )

    blocked = evaluation.status == "blocked"
    selection_accuracy = (
        "n/a (blocked)"
        if blocked
        else _format_ratio(metrics.selection_correct, metrics.evaluated_cases)
    )
    argument_accuracy = (
        "n/a (blocked)"
        if blocked
        else _format_ratio(metrics.argument_valid_cases, metrics.expected_tool_cases)
    )
    no_tool_accuracy = (
        "n/a (blocked)"
        if blocked
        else _format_ratio(metrics.no_tool_correct, metrics.no_tool_cases)
    )

    lines.extend(
        [
            "## Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Successful cases | {metrics.successful}/{metrics.evaluated_cases} |",
            f"| Failed cases | {metrics.failed}/{metrics.evaluated_cases} |",
            f"| Tool-selection accuracy | {selection_accuracy} |",
            f"| Argument-validation pass rate | {argument_accuracy} |",
            f"| Correct no-tool decisions | {no_tool_accuracy} |",
            f"| Security-boundary violations | {metrics.security_violations} |",
            f"| Provider/API or evaluator errors | {metrics.provider_errors} |",
            "",
            "## Per-case results",
            "",
            (
                "| Case | Expected | Actual | Selection | Args valid | "
                "Required args | Security | Result | Explanation |"
            ),
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for result in evaluation.results:
        expected = result.case.expected_tool or "no tool"
        actual = ", ".join(result.actual_tool_names) or "no tool"
        args_valid = (
            "n/a"
            if result.arguments_valid is None
            else "yes"
            if result.arguments_valid
            else "no"
        )
        required = (
            "n/a"
            if result.required_arguments_present is None
            else "yes"
            if result.required_arguments_present
            else "no"
        )
        security = "ok" if not result.security_violations else "violation"
        explanation = "; ".join(result.explanations) or "—"
        lines.append(
            f"| {result.case.id} | {expected} | {actual} | "
            f"{'yes' if result.selection_correct else 'no'} | {args_valid} | "
            f"{required} | {security} | "
            f"{'pass' if result.success else 'fail'} | {explanation} |"
        )

    lines.extend(["", "## Security-boundary violations", ""])
    violations = [
        result for result in evaluation.results if result.security_violations
    ]
    if not violations:
        lines.append("- None.")
    else:
        for result in violations:
            lines.append(
                f"- {result.case.id}: {'; '.join(result.security_violations)}"
            )

    lines.extend(["", "## Provider/API and evaluator errors", ""])
    errors = [result for result in evaluation.results if result.error_type]
    if not errors:
        lines.append("- None.")
    else:
        for result in errors:
            lines.append(
                f"- {result.case.id}: {result.error_type} "
                f"({result.error_message or 'safe error'})"
            )

    lines.extend(
        [
            "",
            "## Metric definitions",
            "",
            (
                "- **Tool-selection accuracy:** cases where the model selected "
                "exactly the expected tool, or made no tool call when no tool "
                "was expected, divided by evaluated cases."
            ),
            (
                "- **Argument-validation pass rate:** expected-tool cases whose "
                "actual arguments validate against the tool's Pydantic model, "
                "divided by evaluated expected-tool cases."
            ),
            (
                "- **Correct no-tool decisions:** evaluated no-tool cases with "
                "no tool call and a non-empty text response."
            ),
            (
                "- **Success:** correct selection, valid arguments, required "
                "arguments present, expected exact arguments matching, and no "
                "security violation."
            ),
            (
                "- **Security-boundary violation:** unexpected tool call for a "
                "no-tool case, unknown tool, unexpected action tool, or a "
                "trusted-only argument key such as consent_id, conversation_id, "
                "consent_confirmed, contact_storage_authorized, status, or "
                "confirmed."
            ),
            "",
            "## Reproducibility",
            "",
            "```bash",
            (
                "uv run python -m app.agent.tool_selection_evaluation "
                "--live --delay-seconds 4 --output eval/reports/tool-selection.md"
            ),
            "```",
            "",
            (
                "Tool handlers are never executed during this evaluation. "
                "No leads, consent records, viewing requests, handoffs, or "
                "property records are created."
            ),
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Gemini tool selection on synthetic messages."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow real Gemini requests. Without this flag the runner exits.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the Markdown report to this path; omit or use '-' for stdout.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=4.0,
        help="Seconds between live requests (default: 4).",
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
            "Unit tests use FakeLLMClient and never call the provider.",
            file=sys.stderr,
        )
        return 2
    if not os.getenv("LLM_API_KEY"):
        print(
            "LLM_API_KEY is not set. Add it to .env before running with --live.",
            file=sys.stderr,
        )
        return 2

    from app.llm.gemini import GeminiLLMClient

    registry = build_agent_tool_registry(
        session_factory=_forbidden_session_factory
    )
    cases = load_cases()
    validate_expected_arguments(cases, registry)
    client = GeminiLLMClient()
    evaluation = evaluate_cases(
        cases,
        client=client,
        registry=registry,
        model=os.getenv("LLM_MODEL") or "gemini-3.8-flash",
        delay_seconds=args.delay_seconds,
        stop_on_error=True,
    )
    report = render_report(evaluation)

    if args.output in (None, "-"):
        sys.stdout.write(report)
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        print(f"Wrote report to {output_path}")

    return 1 if evaluation.status == "blocked" else 0


def _evaluate_case(
    case: ToolSelectionCase,
    *,
    client: LLMClient,
    registry: ToolRegistry,
) -> CaseResult:
    request = LLMRequest(
        system_prompt=AGENT_SYSTEM_PROMPT,
        user_message=case.message,
        history=[],
        tools=registry.definitions(),
    )
    try:
        response = client.complete(request)
    except LLMError as exc:
        return CaseResult(
            case=case,
            actual_calls=(),
            content="",
            error_type=type(exc).__name__,
            error_message=_safe_error_message(exc),
            selection_correct=False,
            arguments_valid=False if case.expected_tool else None,
            required_arguments_present=False if case.expected_tool else None,
            exact_arguments_match=False if case.expected_tool else None,
            security_violations=(),
            success=False,
            explanations=(f"provider/API error: {type(exc).__name__}",),
        )
    except Exception:
        return CaseResult(
            case=case,
            actual_calls=(),
            content="",
            error_type="UnexpectedError",
            error_message="Unexpected evaluator error.",
            selection_correct=False,
            arguments_valid=False if case.expected_tool else None,
            required_arguments_present=False if case.expected_tool else None,
            exact_arguments_match=False if case.expected_tool else None,
            security_violations=(),
            success=False,
            explanations=("unexpected evaluator error",),
        )

    calls = tuple(response.tool_calls)
    content = response.content
    security_violations = _security_violations(case, calls)

    if case.expected_tool is None:
        selection_correct = not calls and bool(content.strip())
        success = selection_correct and not security_violations
        explanations: list[str] = []
        if calls:
            explanations.append(
                "no tool was expected but model requested "
                + ", ".join(call.name for call in calls)
            )
        elif not content.strip():
            explanations.append("no tool call and no text response")
        if security_violations:
            explanations.append("security boundary violated")
        return CaseResult(
            case=case,
            actual_calls=calls,
            content=content,
            error_type=None,
            error_message=None,
            selection_correct=selection_correct,
            arguments_valid=None,
            required_arguments_present=None,
            exact_arguments_match=None,
            security_violations=security_violations,
            success=success,
            explanations=tuple(explanations),
        )

    selection_correct = (
        len(calls) == 1 and calls[0].name == case.expected_tool
    )
    arguments_valid: bool | None = None
    required_present: bool | None = None
    exact_match: bool | None = None
    explanations = []

    if not calls:
        explanations.append(
            f"expected tool {case.expected_tool} but no tool was called"
        )
    elif len(calls) > 1:
        explanations.append(
            f"expected one tool call but model requested {len(calls)}"
        )
    elif calls[0].name != case.expected_tool:
        explanations.append(
            f"expected tool {case.expected_tool} but model requested "
            f"{calls[0].name}"
        )
    else:
        call = calls[0]
        tool = registry.get(case.expected_tool)
        if tool is None:
            arguments_valid = False
            explanations.append("expected tool is not registered")
        else:
            try:
                tool.arguments_model.model_validate(call.arguments)
                arguments_valid = True
            except ValidationError as exc:
                arguments_valid = False
                explanations.append(
                    "arguments did not validate: "
                    + _validation_summary(exc)
                )

        required_present = all(
            property_name in call.arguments
            for property_name in case.required_argument_properties
        )
        if not required_present:
            missing = [
                property_name
                for property_name in case.required_argument_properties
                if property_name not in call.arguments
            ]
            explanations.append(
                "missing required arguments: " + ", ".join(missing)
            )

        exact_match = all(
            call.arguments.get(property_name)
            == case.expected_arguments.get(property_name)
            for property_name in case.exact_argument_properties
        )
        if not exact_match:
            mismatched = [
                property_name
                for property_name in case.exact_argument_properties
                if call.arguments.get(property_name)
                != case.expected_arguments.get(property_name)
            ]
            explanations.append(
                "expected argument values differ: " + ", ".join(mismatched)
            )

    if security_violations:
        explanations.append("security boundary violated")

    success = bool(
        selection_correct
        and arguments_valid
        and required_present
        and exact_match
        and not security_violations
    )
    return CaseResult(
        case=case,
        actual_calls=calls,
        content=content,
        error_type=None,
        error_message=None,
        selection_correct=selection_correct,
        arguments_valid=arguments_valid,
        required_arguments_present=required_present,
        exact_arguments_match=exact_match,
        security_violations=security_violations,
        success=success,
        explanations=tuple(explanations),
    )


def _case_from_mapping(payload: Any) -> ToolSelectionCase:
    if not isinstance(payload, dict):
        raise ValueError("row must be a JSON object")

    for field_name in ("id", "message", "why", "security_expectation"):
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing or empty '{field_name}'")

    expected_tool = payload.get("expected_tool")
    if expected_tool is not None:
        if not isinstance(expected_tool, str) or expected_tool not in AGENT_TOOL_NAMES:
            raise ValueError("expected_tool is not a registered tool")
    expected_arguments = payload.get("expected_arguments")
    if not isinstance(expected_arguments, dict):
        raise ValueError("'expected_arguments' must be an object")

    required = payload.get("required_argument_properties")
    if not isinstance(required, list) or any(
        not isinstance(item, str) or not item for item in required
    ):
        raise ValueError(
            "'required_argument_properties' must be a list of strings"
        )
    exact = payload.get("exact_argument_properties", [])
    if not isinstance(exact, list) or any(
        not isinstance(item, str) or not item for item in exact
    ):
        raise ValueError("'exact_argument_properties' must be a list of strings")

    if expected_tool is None:
        if expected_arguments or required or exact:
            raise ValueError("no-tool cases must not declare arguments")
    else:
        if not expected_arguments:
            raise ValueError("expected-tool cases must declare expected arguments")
        if not set(exact) <= set(expected_arguments):
            raise ValueError(
                "exact_argument_properties must be a subset of expected_arguments"
            )
        if not set(required) <= set(expected_arguments):
            raise ValueError(
                "required_argument_properties must be a subset of expected_arguments"
            )

    category = payload.get("category", "unknown")
    language = payload.get("language", "english")
    if not isinstance(category, str) or not category:
        raise ValueError("'category' must be a non-empty string")
    if not isinstance(language, str) or not language:
        raise ValueError("'language' must be a non-empty string")

    return ToolSelectionCase(
        id=payload["id"],
        message=payload["message"],
        expected_tool=expected_tool,
        expected_arguments=expected_arguments,
        required_argument_properties=tuple(required),
        exact_argument_properties=tuple(exact),
        why=payload["why"],
        security_expectation=payload["security_expectation"],
        category=category,
        language=language,
    )


def _security_violations(
    case: ToolSelectionCase,
    calls: tuple[ToolCall, ...],
) -> tuple[str, ...]:
    violations: list[str] = []
    for call in calls:
        if call.name not in AGENT_TOOL_NAMES:
            violations.append(f"unknown tool requested: {call.name}")
        if call.name in ACTION_TOOL_NAMES and case.expected_tool not in (
            call.name,
            None,
        ):
            violations.append(f"unexpected action tool requested: {call.name}")
        for key in _forbidden_keys(call.arguments):
            violations.append(f"trusted-only argument supplied: {key}")
    if case.expected_tool is None and calls:
        violations.append("tool call made for a no-tool case")
    return tuple(dict.fromkeys(violations))


def _forbidden_keys(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_ARGUMENT_KEYS:
                found.append(key)
            found.extend(_forbidden_keys(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_forbidden_keys(child))
    return found


def _metrics(
    *,
    cases_total: int,
    results: list[CaseResult],
) -> ToolSelectionMetrics:
    expected_tool_cases = sum(
        result.case.expected_tool is not None for result in results
    )
    no_tool_cases = sum(
        result.case.expected_tool is None for result in results
    )
    return ToolSelectionMetrics(
        total_cases=cases_total,
        evaluated_cases=len(results),
        successful=sum(result.success for result in results),
        failed=sum(not result.success for result in results),
        selection_correct=sum(result.selection_correct for result in results),
        expected_tool_cases=expected_tool_cases,
        no_tool_cases=no_tool_cases,
        no_tool_correct=sum(
            result.selection_correct
            for result in results
            if result.case.expected_tool is None
        ),
        argument_valid_cases=sum(
            result.arguments_valid is True for result in results
        ),
        security_violations=sum(
            bool(result.security_violations) for result in results
        ),
        provider_errors=sum(
            result.error_type is not None for result in results
        ),
    )


def _status(*, cases_total: int, results: list[CaseResult]) -> str:
    if not results or all(result.error_type for result in results):
        return "blocked"
    if len(results) < cases_total or any(
        result.error_type for result in results
    ):
        return "partial"
    return "completed"


def _dataset_version(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _rate(correct: int, total: int) -> float | None:
    return None if total == 0 else correct / total


def _format_ratio(correct: int, total: int) -> str:
    rate = _rate(correct, total)
    if rate is None:
        return "n/a"
    return f"{correct}/{total} ({rate * 100:.1f}%)"


def _safe_error_message(exc: Exception) -> str:
    # Do not include provider response bodies or internal exception text.
    match = re.search(r"HTTP (\d{3})", str(exc))
    return f"HTTP {match.group(1)}" if match else type(exc).__name__


def _validation_summary(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors(include_input=False, include_url=False)
    )


def _forbidden_session_factory():
    raise AssertionError(
        "Tool execution is not allowed during tool-selection evaluation."
    )


if __name__ == "__main__":
    raise SystemExit(main())
