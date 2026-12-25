"""Reproducible structural usability rubric for Week 5 handoff summaries.

This module evaluates whether a summary makes the required information
identifiable from representative scenarios. It does not claim a timed human
30-second study; that limitation is reported explicitly in the generated
report.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.handoff import (
    HANDOFF_REASONS,
    build_handoff_summary,
    validate_handoff_summary,
)
from app.preferences import PreferenceValues

RUBRIC_ELEMENTS: tuple[tuple[str, str], ...] = (
    (
        "customer_requirements",
        "Customer requirements are explicit and usable.",
    ),
    (
        "relevant_preferences",
        "Stored search preferences are present and match the requirements.",
    ),
    (
        "properties_discussed",
        "Relevant properties discussed are identifiable.",
    ),
    (
        "escalation_reason",
        "The reason for escalation is unambiguous.",
    ),
    (
        "consented_contact",
        "Contact information is present only when consent authorizes it.",
    ),
    (
        "suggested_next_action",
        "A clear suggested next action is present.",
    ),
)


@dataclass(frozen=True)
class HandoffScenario:
    id: str
    title: str
    reason: str
    preferences: PreferenceValues
    properties: tuple[dict[str, Any], ...] = ()
    contact_details: dict[str, Any] | None = None
    contact_authorized: bool = False
    prohibited_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class RubricCheck:
    element: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class HandoffScenarioResult:
    scenario: HandoffScenario
    summary: dict[str, Any]
    checks: tuple[RubricCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


@dataclass(frozen=True)
class HandoffEvaluation:
    results: tuple[HandoffScenarioResult, ...]

    @property
    def scenarios_total(self) -> int:
        return len(self.results)

    @property
    def scenarios_passed(self) -> int:
        return sum(1 for result in self.results if result.passed)


def representative_scenarios() -> tuple[HandoffScenario, ...]:
    bole_rent = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        max_budget_etb=60_000,
    )
    yeka_sale = PreferenceValues(
        area="Yeka",
        listing_type="sale",
        property_type="house",
        min_budget_etb=30_000_000,
    )
    contact = {
        "name": "Abebe Tesfaye",
        "phone": "+251911234567",
        "email": "abebe@example.com",
    }
    property_125 = {
        "id": 125,
        "title": "SYNTH-125",
        "listing_type": "rent",
        "property_type": "apartment",
        "price_etb": 55_000,
        "bedrooms": 2,
        "area": {"name": "Bole"},
    }
    property_126 = {
        "id": 126,
        "title": "SYNTH-126",
        "listing_type": "sale",
        "property_type": "house",
        "price_etb": 32_000_000,
        "bedrooms": 4,
        "area": {"name": "Yeka"},
    }
    return (
        HandoffScenario(
            id="H-01",
            title="Explicit human request with consented contact",
            reason="explicit_human_request",
            preferences=bole_rent,
            properties=(property_125,),
            contact_details=contact,
            contact_authorized=True,
        ),
        HandoffScenario(
            id="H-02",
            title="Complaint without contact consent",
            reason="complaint",
            preferences=yeka_sale,
            properties=(property_126,),
            prohibited_values=("Hanna Bekele", "+251922345678"),
        ),
        HandoffScenario(
            id="H-03",
            title="Legal/financial question with no property discussion",
            reason="legal_or_financial_advice",
            preferences=bole_rent,
        ),
        HandoffScenario(
            id="H-04",
            title="Unanswerable question after a property search",
            reason="unanswerable",
            preferences=bole_rent,
            properties=(property_125,),
        ),
        HandoffScenario(
            id="H-05",
            title="Escalation for a do-not-contact customer",
            reason="explicit_human_request",
            preferences=bole_rent,
            properties=(property_125,),
            prohibited_values=("Abebe Tesfaye", "+251911234567"),
        ),
        HandoffScenario(
            id="H-06",
            title="Viewing follow-up with multiple discussed properties",
            reason="explicit_human_request",
            preferences=yeka_sale,
            properties=(property_125, property_126),
            contact_details=contact,
            contact_authorized=True,
        ),
    )


def _serialized(summary: Mapping[str, Any]) -> str:
    return json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str)


def evaluate_summary(
    scenario: HandoffScenario,
) -> HandoffScenarioResult:
    summary = build_handoff_summary(
        reason=scenario.reason,
        preferences=scenario.preferences,
        properties_discussed=scenario.properties,
        contact_details=(
            scenario.contact_details if scenario.contact_authorized else None
        ),
    )
    expected_preferences = {
        key: value
        for key, value in scenario.preferences.as_dict().items()
        if value is not None
    }
    expected_property_ids = [
        item["id"] for item in scenario.properties
    ]
    serialized = _serialized(summary)
    checks: list[RubricCheck] = []

    try:
        validate_handoff_summary(summary)
        validation_detail = "summary validation passed"
        validation_passed = True
    except ValueError as exc:
        validation_detail = f"summary validation failed: {exc}"
        validation_passed = False

    requirements = summary.get("customer_requirements")
    checks.append(
        RubricCheck(
            "customer_requirements",
            validation_passed
            and isinstance(requirements, Mapping)
            and dict(requirements) == expected_preferences,
            validation_detail,
        )
    )

    preferences = summary.get("saved_preferences")
    checks.append(
        RubricCheck(
            "relevant_preferences",
            isinstance(preferences, Mapping)
            and dict(preferences) == expected_preferences,
            "saved preferences match the scenario",
        )
    )

    properties = summary.get("properties_discussed")
    actual_property_ids = (
        [item.get("id") for item in properties if isinstance(item, Mapping)]
        if isinstance(properties, list)
        else []
    )
    checks.append(
        RubricCheck(
            "properties_discussed",
            actual_property_ids == expected_property_ids,
            f"expected property IDs {expected_property_ids}, got "
            f"{actual_property_ids}",
        )
    )

    checks.append(
        RubricCheck(
            "escalation_reason",
            summary.get("reason") == scenario.reason
            and summary.get("reason_for_escalation") == scenario.reason
            and scenario.reason in HANDOFF_REASONS,
            f"reason={summary.get('reason')!r}",
        )
    )

    contact = summary.get("contact_details")
    if scenario.contact_authorized:
        contact_ok = contact == scenario.contact_details
        contact_detail = "consented contact present"
    else:
        contact_ok = contact is None and all(
            value not in serialized for value in scenario.prohibited_values
        )
        contact_detail = "contact omitted without consent"
    checks.append(RubricCheck("consented_contact", contact_ok, contact_detail))

    next_action = summary.get("suggested_next_action")
    checks.append(
        RubricCheck(
            "suggested_next_action",
            isinstance(next_action, str) and bool(next_action.strip()),
            f"next_action={next_action!r}",
        )
    )

    return HandoffScenarioResult(
        scenario=scenario,
        summary=summary,
        checks=tuple(checks),
    )


def evaluate_scenarios(
    scenarios: Sequence[HandoffScenario] | None = None,
) -> HandoffEvaluation:
    selected = tuple(scenarios or representative_scenarios())
    return HandoffEvaluation(
        results=tuple(evaluate_summary(scenario) for scenario in selected)
    )


def render_report(evaluation: HandoffEvaluation) -> str:
    lines = [
        "# Week 5 handoff usability rubric evaluation",
        "",
        "## Method",
        "",
        "Each representative handoff summary is built with the production",
        "`build_handoff_summary()` function and checked against six rubric",
        "elements. This is a deterministic structural evaluation of whether the",
        "information needed by a human agent is explicitly present and mutually",
        "consistent.",
        "",
        "## Rubric",
        "",
        "| Element | Requirement |",
        "| --- | --- |",
    ]
    for element, description in RUBRIC_ELEMENTS:
        lines.append(f"| `{element}` | {description} |")

    lines.extend(
        [
            "",
            "## Representative scenarios",
            "",
            "| Scenario | Description | Structural result |",
            "| --- | --- | --- |",
        ]
    )
    for result in evaluation.results:
        status = "PASS" if result.passed else "FAIL"
        lines.append(
            f"| {result.scenario.id} | {result.scenario.title} | {status} |"
        )

    lines.extend(
        [
            "",
            "## Element results",
            "",
            (
                f"Scenarios meeting every rubric element: "
                f"{evaluation.scenarios_passed}/{evaluation.scenarios_total}"
            ),
            "",
            "| Scenario | Element | Result | Detail |",
            "| --- | --- | --- | --- |",
        ]
    )
    for result in evaluation.results:
        for check in result.checks:
            status = "PASS" if check.passed else "FAIL"
            lines.append(
                f"| {result.scenario.id} | `{check.element}` | {status} | "
                f"{check.detail} |"
            )

    lines.extend(
        [
            "",
            "## Timed 30-second evaluation status",
            "",
            "No timed human-agent session has been conducted as part of this",
            "repository evaluation. The 30-second target is therefore **not",
            "empirically verified** by these structural results. To complete a",
            "timed study, run the same six scenarios with human agents, record",
            "elapsed time to identify all six elements, and report each pass or",
            "failure with the timing source.",
            "",
            "## Limitations",
            "",
            "- The rubric checks structural presence and consistency, not reading",
            "  speed or comprehension by a human agent.",
            "- The evaluation scenarios are synthetic and cover representative",
            "  Week 5 flows, not every possible customer conversation.",
            "- A summary omitting contact details for a no-consent scenario is",
            "  treated as correct because contact storage is unauthorized.",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render the Week 5 handoff usability rubric evaluation."
    )
    parser.add_argument(
        "--output",
        help="Optional Markdown output file.",
    )
    args = parser.parse_args(argv)
    report = render_report(evaluate_scenarios())
    if args.output:
        Path(args.output).write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
