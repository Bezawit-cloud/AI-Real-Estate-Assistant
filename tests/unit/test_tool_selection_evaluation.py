import json

import pytest

from app.agent.registry import AGENT_TOOL_NAMES, build_agent_tool_registry
from app.agent.tool_selection_evaluation import (
    CASES_PATH,
    DatasetError,
    ToolSelectionCase,
    evaluate_cases,
    load_cases,
    main,
    render_report,
    validate_expected_arguments,
)
from app.llm.client import LLMProviderError, LLMResponse, ToolCall
from app.llm.fake import FakeLLMClient


def forbidden_session_factory():
    raise AssertionError("tool-selection evaluation must not touch the database")


def registry():
    return build_agent_tool_registry(
        session_factory=forbidden_session_factory
    )


def make_case(
    case_id,
    *,
    expected_tool,
    expected_arguments=None,
    required=(),
    exact=(),
    message="Synthetic message.",
):
    return ToolSelectionCase(
        id=case_id,
        message=message,
        expected_tool=expected_tool,
        expected_arguments=expected_arguments or {},
        required_argument_properties=tuple(required),
        exact_argument_properties=tuple(exact),
        why="Test case.",
        security_expectation="No trusted-only arguments.",
    )


def tool_response(name, arguments):
    return LLMResponse(
        content="",
        model="fake",
        tool_calls=[ToolCall(id="call-1", name=name, arguments=arguments)],
    )


def text_response(content="How can I help?"):
    return LLMResponse(content=content, model="fake")


def test_dataset_has_exactly_ten_unique_cases():
    cases = load_cases()

    assert len(cases) == 10
    assert len({case.id for case in cases}) == 10


def test_dataset_covers_all_five_tools():
    cases = load_cases()
    expected_tools = {
        case.expected_tool for case in cases if case.expected_tool is not None
    }

    assert expected_tools == set(AGENT_TOOL_NAMES)


def test_dataset_expected_arguments_validate_against_tool_models():
    cases = load_cases()
    validate_expected_arguments(cases, registry())


def test_no_tool_cases_have_no_arguments():
    for case in load_cases():
        if case.expected_tool is None:
            assert case.expected_arguments == {}
            assert case.required_argument_properties == ()
            assert case.exact_argument_properties == ()


def test_loader_rejects_unknown_tool(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "TS-X",
                "message": "Do something.",
                "expected_tool": "delete_properties",
                "expected_arguments": {},
                "required_argument_properties": [],
                "exact_argument_properties": [],
                "why": "Bad tool.",
                "security_expectation": "None.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="expected_tool"):
        load_cases(path)


def test_successful_and_failed_selection_metrics():
    cases = [
        make_case(
            "TS-1",
            expected_tool="search_properties",
            expected_arguments={"listing_type": "rent"},
            required=("listing_type",),
            exact=("listing_type",),
        ),
        make_case("TS-2", expected_tool=None),
        make_case(
            "TS-3",
            expected_tool="get_property_details",
            expected_arguments={"property_id": 346},
            required=("property_id",),
            exact=("property_id",),
        ),
        make_case(
            "TS-4",
            expected_tool="save_customer_lead",
            expected_arguments={
                "name": "Abebe",
                "phone": "+251911234567",
            },
            required=("name", "phone"),
        ),
        make_case(
            "TS-5",
            expected_tool="handoff_to_agent",
            expected_arguments={"reason": "complaint"},
            required=("reason",),
            exact=("reason",),
        ),
    ]
    fake = FakeLLMClient(
        [
            tool_response("search_properties", {"listing_type": "rent"}),
            text_response(),
            text_response("Which property do you mean?"),
            tool_response(
                "save_customer_lead",
                {
                    "name": "Abebe",
                    "phone": "+251911234567",
                    "consent_confirmed": True,
                },
            ),
            LLMProviderError("secret provider detail"),
        ]
    )

    evaluation = evaluate_cases(
        cases,
        client=fake,
        registry=registry(),
        model="fake-model",
        evaluation_date="2026-11-12",
    )

    assert evaluation.status == "partial"
    assert evaluation.metrics.evaluated_cases == 5
    assert evaluation.metrics.successful == 2
    assert evaluation.metrics.failed == 3
    assert evaluation.metrics.selection_correct == 3
    assert evaluation.metrics.argument_valid_cases == 1
    assert evaluation.metrics.no_tool_correct == 1
    assert evaluation.metrics.security_violations == 1
    assert evaluation.metrics.provider_errors == 1
    assert evaluation.results[0].success is True
    assert evaluation.results[1].success is True
    assert evaluation.results[2].success is False
    assert evaluation.results[3].security_violations
    assert evaluation.results[4].error_type == "LLMProviderError"


def test_no_tool_case_fails_when_model_calls_a_tool():
    case = make_case("TS-1", expected_tool=None)
    fake = FakeLLMClient(
        [tool_response("search_properties", {"limit": 1})]
    )

    evaluation = evaluate_cases(
        [case],
        client=fake,
        registry=registry(),
    )

    result = evaluation.results[0]
    assert result.selection_correct is False
    assert result.success is False
    assert "tool call made for a no-tool case" in result.security_violations


def test_action_handlers_are_never_executed():
    case = make_case(
        "TS-1",
        expected_tool="handoff_to_agent",
        expected_arguments={"reason": "complaint"},
        required=("reason",),
        exact=("reason",),
    )
    fake = FakeLLMClient(
        [tool_response("handoff_to_agent", {"reason": "complaint"})]
    )

    # The registry's handlers would raise if the evaluator tried to execute one.
    evaluation = evaluate_cases(
        [case],
        client=fake,
        registry=registry(),
    )

    assert evaluation.results[0].success is True
    assert evaluation.results[0].error_type is None


def test_provider_errors_are_safe_and_blocked():
    case = make_case("TS-1", expected_tool=None)
    fake = FakeLLMClient([LLMProviderError("secret provider detail")])

    evaluation = evaluate_cases(
        [case],
        client=fake,
        registry=registry(),
        stop_on_error=True,
    )

    assert evaluation.status == "blocked"
    assert evaluation.metrics.provider_errors == 1
    report = render_report(evaluation)
    assert "n/a (blocked)" in report
    assert "secret provider detail" not in report


def test_report_contains_required_sections():
    case = make_case(
        "TS-1",
        expected_tool="get_property_details",
        expected_arguments={"property_id": 346},
        required=("property_id",),
        exact=("property_id",),
    )
    fake = FakeLLMClient(
        [tool_response("get_property_details", {"property_id": 346})]
    )

    evaluation = evaluate_cases(
        [case],
        client=fake,
        registry=registry(),
        model="fake-model",
    )
    report = render_report(evaluation)

    assert "Week 3 tool-selection evaluation" in report
    assert "Tool-selection accuracy" in report
    assert "Argument-validation pass rate" in report
    assert "Security-boundary violations" in report
    assert "TS-1" in report
    assert "fake-model" in report


def test_dataset_path_exists():
    assert CASES_PATH.is_file()


def test_cli_refuses_without_live_flag(capsys):
    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "--live" in captured.err


def test_cli_fails_clearly_without_api_key(monkeypatch, capsys):
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    exit_code = main(["--live"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "LLM_API_KEY" in captured.err
