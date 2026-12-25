"""Unit tests for the reproducible handoff usability rubric."""

from __future__ import annotations

from app.handoff_evaluation import (
    RUBRIC_ELEMENTS,
    evaluate_scenarios,
    evaluate_summary,
    render_report,
    representative_scenarios,
)


def test_representative_handoff_scenarios_cover_rubric_elements():
    scenarios = representative_scenarios()

    assert len(scenarios) >= 6
    assert {scenario.id for scenario in scenarios} == {
        f"H-{index:02d}" for index in range(1, 7)
    }
    assert {element for element, _ in RUBRIC_ELEMENTS} == {
        "customer_requirements",
        "relevant_preferences",
        "properties_discussed",
        "escalation_reason",
        "consented_contact",
        "suggested_next_action",
    }
    assert any(scenario.contact_authorized for scenario in scenarios)
    assert any(not scenario.contact_authorized for scenario in scenarios)


def test_structural_rubric_passes_for_representative_scenarios():
    evaluation = evaluate_scenarios()

    assert evaluation.scenarios_total == 6
    assert evaluation.scenarios_passed == 6
    for result in evaluation.results:
        assert result.passed, [
            (check.element, check.detail)
            for check in result.checks
            if not check.passed
        ]
        assert len(result.checks) == len(RUBRIC_ELEMENTS)


def test_no_consent_scenario_omits_contact_in_summary():
    scenario = representative_scenarios()[1]
    result = evaluate_summary(scenario)
    assert result.passed
    assert result.summary["contact_details"] is None


def test_report_records_timed_evaluation_limitation_explicitly():
    report = render_report(evaluate_scenarios())

    assert "Week 5 handoff usability rubric evaluation" in report
    assert "Scenarios meeting every rubric element: 6/6" in report
    assert "30-second target is therefore **not" in report
    assert "empirically verified" in report
    assert "Timed 30-second evaluation status" in report
