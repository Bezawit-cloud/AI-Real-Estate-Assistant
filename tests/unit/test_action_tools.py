import pytest
from pydantic import ValidationError

from app.agent.action_tools import (
    CREATE_VIEWING_REQUEST_TOOL,
    HANDOFF_TO_AGENT_TOOL,
    SAVE_CUSTOMER_LEAD_TOOL,
    CreateViewingRequestArgs,
    HandoffToAgentArgs,
    SaveCustomerLeadArgs,
    build_action_tool_registry,
    build_action_tools,
)
from app.agent.registry import AGENT_TOOL_NAMES, build_agent_tool_registry
from app.agent.tools import ToolRegistry
from app.llm.client import ToolCall


def test_save_lead_arguments_accept_phone_or_email():
    phone_args = SaveCustomerLeadArgs(
        name="  Abebe  ",
        phone="+251 91 123 4567",
        property_id=7,
    )
    email_args = SaveCustomerLeadArgs(
        name="Abebe",
        email="  ABEBE@EXAMPLE.COM ",
    )

    assert phone_args.name == "Abebe"
    assert phone_args.phone == "+251 91 123 4567"
    assert phone_args.property_id == 7
    assert email_args.email == "abebe@example.com"
    assert email_args.property_id is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "phone": "+251911234567"},
        {"name": "Abebe"},
        {"name": "Abebe", "phone": "abc"},
        {"name": "Abebe", "email": "not-an-email"},
        {"name": "Abebe", "phone": "+251911234567", "property_id": 0},
        {
            "name": "Abebe",
            "phone": "+251911234567",
            "consent_confirmed": True,
        },
    ],
)
def test_invalid_lead_arguments_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        SaveCustomerLeadArgs(**kwargs)


def test_viewing_arguments_require_property_and_contact():
    arguments = CreateViewingRequestArgs(
        property_id=7,
        name="Abebe",
        phone="+251911234567",
        preferred_time_text="  Saturday morning  ",
    )

    assert arguments.property_id == 7
    assert arguments.preferred_time_text == "Saturday morning"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "Abebe", "phone": "+251911234567"},
        {"property_id": 0, "name": "Abebe", "phone": "+251911234567"},
        {"property_id": 7, "name": "Abebe"},
        {
            "property_id": 7,
            "name": "Abebe",
            "phone": "+251911234567",
            "preferred_time_text": "   ",
        },
        {
            "property_id": 7,
            "name": "Abebe",
            "phone": "+251911234567",
            "contact_storage_authorized": True,
        },
    ],
)
def test_invalid_viewing_arguments_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        CreateViewingRequestArgs(**kwargs)


def test_handoff_arguments_accept_optional_customer_and_property():
    arguments = HandoffToAgentArgs(
        reason="explicit_human_request",
        note="  Please call me.  ",
        customer_name="  Abebe  ",
        email="ABEBE@EXAMPLE.COM",
        property_id=7,
    )

    assert arguments.reason == "explicit_human_request"
    assert arguments.note == "Please call me."
    assert arguments.customer_name == "Abebe"
    assert arguments.email == "abebe@example.com"


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"reason": "unknown"},
        {"reason": "complaint", "note": "   "},
        {"reason": "complaint", "customer_name": "   "},
        {"reason": "complaint", "phone": "abc"},
        {"reason": "complaint", "email": "not-an-email"},
        {"reason": "complaint", "property_id": 0},
        {"reason": "complaint", "consent_confirmed": True},
        {"reason": "complaint", "contact_storage_authorized": True},
    ],
)
def test_invalid_handoff_arguments_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        HandoffToAgentArgs(**kwargs)


def test_action_registry_exposes_only_three_tools():
    registry = build_action_tool_registry(session_factory=lambda: None)

    assert {definition.name for definition in registry.definitions()} == {
        SAVE_CUSTOMER_LEAD_TOOL,
        CREATE_VIEWING_REQUEST_TOOL,
        HANDOFF_TO_AGENT_TOOL,
    }


def test_combined_registry_exposes_all_five_tools():
    registry = build_agent_tool_registry(session_factory=lambda: None)

    assert {
        definition.name for definition in registry.definitions()
    } == AGENT_TOOL_NAMES


def test_registered_action_tool_can_be_denied_by_custom_registry():
    tools = build_action_tools(session_factory=lambda: None)
    registry = ToolRegistry(allowed_tools={SAVE_CUSTOMER_LEAD_TOOL})
    for tool in tools:
        registry.register(tool)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={
                "property_id": 1,
                "name": "Abebe",
                "phone": "+251911234567",
            },
        )
    )

    assert result.result["error"]["code"] == "permission_denied"


def test_consent_argument_cannot_bypass_trusted_context():
    def forbidden_session():
        raise AssertionError("database must not be opened")

    registry = build_action_tool_registry(session_factory=forbidden_session)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SAVE_CUSTOMER_LEAD_TOOL,
            arguments={
                "name": "Abebe",
                "phone": "+251911234567",
                "consent_confirmed": True,
            },
        )
    )

    assert result.result["error"]["code"] == "invalid_arguments"


def test_missing_trusted_consent_never_opens_a_session():
    def forbidden_session():
        raise AssertionError("database must not be opened")

    registry = build_action_tool_registry(session_factory=forbidden_session)

    result = registry.execute(
        ToolCall(
            id="call-1",
            name=SAVE_CUSTOMER_LEAD_TOOL,
            arguments={"name": "Abebe", "phone": "+251911234567"},
        )
    )

    assert result.result["error"]["code"] == "consent_required"
