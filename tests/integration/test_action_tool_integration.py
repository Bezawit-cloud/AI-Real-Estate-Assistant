import json

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.agent.action_tools import (
    CREATE_VIEWING_REQUEST_TOOL,
    HANDOFF_TO_AGENT_TOOL,
    SAVE_CUSTOMER_LEAD_TOOL,
    build_action_tool_registry,
)
from app.agent.registry import build_agent_tool_registry
from app.agent.tools import ToolContext
from app.db.actions import (
    LEAD_CAPTURE_PURPOSE,
    ConsentRequiredError,
    create_lead,
    record_consent,
)
from app.db.engine import engine
from app.db.models import ConsentRecord, Handoff, Lead, Property, ViewingRequest
from app.llm.client import ToolCall


@pytest.fixture(autouse=True)
def clean_action_tables():
    _clear_action_tables()
    yield
    _clear_action_tables()


def _clear_action_tables():
    with Session(engine) as session:
        session.execute(text("DELETE FROM handoffs"))
        session.execute(text("DELETE FROM viewing_requests"))
        session.execute(text("DELETE FROM leads"))
        session.execute(text("DELETE FROM consent_records"))
        session.commit()


@pytest.fixture()
def session():
    with Session(engine) as database_session:
        yield database_session


def session_factory():
    return Session(engine)


CONVERSATION_ID = "conv-action-test"


def record_lead_consent(
    *,
    granted=True,
    purpose=LEAD_CAPTURE_PURPOSE,
    conversation_id=CONVERSATION_ID,
):
    with Session(engine) as session:
        consent = record_consent(
            session,
            conversation_id=conversation_id,
            purpose=purpose,
            wording_shown="I agree to be contacted about this property.",
            granted=granted,
        )
        session.commit()
        return consent.id


def lead_call(**overrides):
    arguments = {
        "name": "Abebe Tesfaye",
        "phone": "+251911234567",
        "property_id": None,
    }
    arguments.update(overrides)
    return ToolCall(
        id="call-lead",
        name=SAVE_CUSTOMER_LEAD_TOOL,
        arguments=arguments,
    )


def test_valid_lead_creation(session):
    consent_id = record_lead_consent()
    property_id = session.scalar(select(func.min(Property.id)))
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        lead_call(property_id=property_id),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["status"] == "ok"
    data = result.result["data"]
    assert data["status"] == "new"
    assert data["duplicate"] is False

    lead = session.get(Lead, data["lead_id"])
    assert lead is not None
    assert lead.consent_id == consent_id
    assert lead.name == "Abebe Tesfaye"
    assert lead.phone == "+251911234567"
    assert lead.property_id == property_id
    assert lead.status == "new"


def test_missing_consent_creates_no_lead(session):
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(lead_call())

    assert result.result["error"]["code"] == "consent_required"
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_denied_consent_creates_no_lead(session):
    consent_id = record_lead_consent(granted=False)
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        lead_call(),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["error"]["code"] == "consent_denied"
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_wrong_consent_purpose_creates_no_lead(session):
    consent_id = record_lead_consent(purpose="marketing")
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        lead_call(),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["error"]["code"] == "consent_denied"
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_consent_from_another_conversation_is_rejected(session):
    consent_id = record_lead_consent(conversation_id="conv-other")
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        lead_call(),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["error"]["code"] == "consent_denied"
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_legacy_consent_without_conversation_is_rejected(session):
    with Session(engine) as database_session:
        consent = ConsentRecord(
            conversation_id=None,
            purpose=LEAD_CAPTURE_PURPOSE,
            wording_shown="Legacy consent without conversation ownership.",
            granted=True,
        )
        database_session.add(consent)
        database_session.commit()
        consent_id = consent.id

    registry = build_action_tool_registry(session_factory=session_factory)
    result = registry.execute(
        lead_call(),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["error"]["code"] == "consent_denied"
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_model_consent_argument_cannot_bypass_context(session):
    consent_id = record_lead_consent()
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        lead_call(consent_confirmed=True),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["error"]["code"] == "invalid_arguments"
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_duplicate_lead_is_reused(session):
    consent_id = record_lead_consent()
    registry = build_action_tool_registry(session_factory=session_factory)

    first = registry.execute(
        lead_call(),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )
    second = registry.execute(
        lead_call(),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert second.result["data"]["duplicate"] is True
    assert second.result["data"]["lead_id"] == first.result["data"]["lead_id"]
    assert session.scalar(select(func.count()).select_from(Lead)) == 1


def test_lead_with_invalid_property_is_rejected(session):
    consent_id = record_lead_consent()
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        lead_call(property_id=999_999_999),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["error"]["code"] == "invalid_property"
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_database_layer_refuses_lead_without_consent(session):
    with pytest.raises(ConsentRequiredError):
        create_lead(
            session,
            consent_id=999_999_999,
            conversation_id=CONVERSATION_ID,
            name="Abebe",
            phone="+251911234567",
            email=None,
            property_id=None,
        )
    session.rollback()


def test_database_layer_refuses_cross_conversation_consent(session):
    consent_id = record_lead_consent(conversation_id="conv-other")

    with pytest.raises(ConsentRequiredError):
        create_lead(
            session,
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
            name="Abebe",
            phone="+251911234567",
            email=None,
            property_id=None,
        )
    session.rollback()
    assert session.scalar(select(func.count()).select_from(Lead)) == 0


def test_valid_viewing_request_is_requested_not_confirmed(session):
    property_id = session.scalar(select(func.min(Property.id)))
    consent_id = record_lead_consent()
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-viewing",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={
                "property_id": property_id,
                "name": "Abebe Tesfaye",
                "phone": "+251911234567",
                "preferred_time_text": "Saturday morning",
            },
        ),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["status"] == "ok"
    data = result.result["data"]
    assert data["status"] == "requested"

    request = session.get(ViewingRequest, data["viewing_request_id"])
    assert request is not None
    assert request.conversation_id == CONVERSATION_ID
    assert request.consent_id == consent_id
    assert request.property_id == property_id
    assert request.preferred_time_text == "Saturday morning"
    assert request.status == "requested"


def test_viewing_request_with_invalid_property_is_rejected(session):
    consent_id = record_lead_consent()
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-viewing",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={
                "property_id": 999_999_999,
                "name": "Abebe Tesfaye",
                "phone": "+251911234567",
            },
        ),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["error"]["code"] == "invalid_property"
    assert session.scalar(select(func.count()).select_from(ViewingRequest)) == 0


def test_viewing_contact_requires_trusted_authorization(session):
    property_id = session.scalar(select(func.min(Property.id)))
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-viewing",
            name=CREATE_VIEWING_REQUEST_TOOL,
            arguments={
                "property_id": property_id,
                "name": "Abebe Tesfaye",
                "phone": "+251911234567",
            },
        )
    )

    assert result.result["error"]["code"] == "contact_not_authorized"
    assert session.scalar(select(func.count()).select_from(ViewingRequest)) == 0


def test_valid_handoff_is_open_and_not_claimed_as_answered(session):
    property_id = session.scalar(select(func.min(Property.id)))
    consent_id = record_lead_consent()
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-handoff",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={
                "reason": "explicit_human_request",
                "note": "Please call me.",
                "customer_name": "Abebe Tesfaye",
                "phone": "+251911234567",
                "property_id": property_id,
            },
        ),
        context=ToolContext(
            consent_id=consent_id,
            conversation_id=CONVERSATION_ID,
        ),
    )

    assert result.result["status"] == "ok"
    data = result.result["data"]
    assert data["status"] == "open"

    handoff = session.get(Handoff, data["handoff_id"])
    assert handoff is not None
    assert handoff.conversation_id == CONVERSATION_ID
    assert handoff.consent_id == consent_id
    assert handoff.reason == "explicit_human_request"
    assert handoff.note == "Please call me."
    assert handoff.customer_name == "Abebe Tesfaye"
    assert handoff.property_id == property_id
    assert handoff.status == "open"
    assert handoff.summary["reason"] == "explicit_human_request"
    assert handoff.summary["contact_details"]["phone"] == "+251911234567"
    assert handoff.summary["properties_discussed"][0]["id"] == property_id


def test_handoff_without_contact_works_without_contact_authorization(session):
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-handoff",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={"reason": "unanswerable"},
        )
    )

    assert result.result["status"] == "ok"
    handoff = session.get(Handoff, result.result["data"]["handoff_id"])
    assert handoff is not None
    assert handoff.status == "open"


def test_handoff_contact_requires_trusted_authorization(session):
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-handoff",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={
                "reason": "complaint",
                "customer_name": "Abebe",
                "phone": "+251911234567",
            },
        )
    )

    assert result.result["error"]["code"] == "contact_not_authorized"
    assert session.scalar(select(func.count()).select_from(Handoff)) == 0


def test_handoff_with_invalid_property_is_rejected(session):
    registry = build_action_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-handoff",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={
                "reason": "complaint",
                "property_id": 999_999_999,
            },
        )
    )

    assert result.result["error"]["code"] == "invalid_property"
    assert session.scalar(select(func.count()).select_from(Handoff)) == 0


def test_database_failure_is_reported_safely():
    def broken_session_factory():
        raise RuntimeError("internal database password is secret")

    registry = build_action_tool_registry(session_factory=broken_session_factory)

    result = registry.execute(
        ToolCall(
            id="call-handoff",
            name=HANDOFF_TO_AGENT_TOOL,
            arguments={"reason": "complaint"},
        )
    )

    assert result.result["error"]["code"] == "handler_error"
    serialized = json.dumps(result.result)
    assert "internal database password" not in serialized
    assert "RuntimeError" not in serialized


def test_existing_read_only_tools_still_work_in_combined_registry():
    registry = build_agent_tool_registry(session_factory=session_factory)

    result = registry.execute(
        ToolCall(
            id="call-search",
            name="search_properties",
            arguments={"listing_type": "rent", "limit": 1},
        )
    )

    assert result.result["status"] == "ok"
    assert result.result["data"]["match_status"] == "match"
    assert result.result["data"]["count"] == 1


def test_action_tables_are_cleared_between_tests(session):
    # The autouse fixture runs before this test; this confirms the baseline.
    assert session.scalar(select(func.count()).select_from(ConsentRecord)) == 0
    assert session.scalar(select(func.count()).select_from(Lead)) == 0
    assert session.scalar(select(func.count()).select_from(ViewingRequest)) == 0
    assert session.scalar(select(func.count()).select_from(Handoff)) == 0
