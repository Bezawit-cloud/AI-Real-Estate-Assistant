"""Unit tests for deterministic handoff and viewing safety helpers."""

from __future__ import annotations

import json

import pytest

from app.handoff import (
    ESCALATION_REPLIES,
    REQUIRED_HANDOFF_SUMMARY_KEYS,
    build_handoff_summary,
    claims_human_responded,
    detect_escalation_reason,
    escalation_reply,
    extract_properties_discussed,
    validate_handoff_summary,
)
from app.llm.client import LLMToolResultMessage, ToolResult
from app.preferences import PreferenceValues
from app.viewing import (
    VIEWING_REQUEST_SUBMITTED_REPLY,
    VIEWING_UNCONFIRMED_REPLY,
    claims_viewing_confirmed,
    claims_viewing_submitted,
)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("I need a human.", "explicit_human_request"),
        ("Please connect me to a live agent.", "explicit_human_request"),
        ("Can I speak with a real person?", "explicit_human_request"),
        ("Should I sue my landlord?", "legal_or_financial_advice"),
        ("What are the tax implications of buying?", "legal_or_financial_advice"),
        ("Can you give me financial advice?", "legal_or_financial_advice"),
        ("I want to file a complaint.", "complaint"),
        ("I'm unhappy with the service.", "complaint"),
        ("Who is the owner of property 125?", "unanswerable"),
        ("What is the crime rate in Bole?", "unanswerable"),
        ("Can you guarantee the future price?", "unanswerable"),
    ],
)
def test_escalation_triggers_are_detected(message, expected):
    assert detect_escalation_reason(message) == expected


@pytest.mark.parametrize(
    "message",
    [
        "I'd like to visit property 125 tomorrow.",
        "Find a 2-bedroom apartment in Bole.",
        "What is the price of property 125?",
        "I don't want to speak to a human.",
        "Hello",
    ],
)
def test_non_escalation_messages_are_not_misclassified(message):
    assert detect_escalation_reason(message) is None


def test_handoff_summary_contains_required_structure():
    preferences = PreferenceValues(
        area="Bole",
        bedrooms=2,
        max_budget_etb=60_000,
        furnished=True,
    )
    summary = build_handoff_summary(
        reason="complaint",
        preferences=preferences,
        properties_discussed=[
            {
                "id": 125,
                "title": "SYNTH-125",
                "area": {"id": 1, "name": "Bole"},
                "price_etb": 55_000,
                "listing_type": "rent",
            }
        ],
        contact_details={
            "name": "Abebe",
            "phone": "+251911234567",
            "email": "abebe@example.com",
        },
        note="Please call +251911234567.",
    )

    assert REQUIRED_HANDOFF_SUMMARY_KEYS <= set(summary)
    assert summary["saved_preferences"]["area"] == "Bole"
    assert summary["customer_requirements"]["bedrooms"] == 2
    assert summary["properties_discussed"][0]["id"] == 125
    assert summary["properties_discussed"][0]["area"] == "Bole"
    assert summary["reason"] == "complaint"
    assert summary["reason_for_escalation"] == "complaint"
    assert summary["contact_details"]["phone"] == "+251911234567"
    assert summary["suggested_next_action"]
    assert "+251911234567" not in summary["note"]
    validate_handoff_summary(summary)
    json.dumps(summary)


def test_handoff_summary_omits_contact_details_without_consent():
    summary = build_handoff_summary(
        reason="explicit_human_request",
        preferences=PreferenceValues(),
        properties_discussed=[],
        contact_details=None,
    )

    assert summary["contact_details"] is None
    assert "phone" not in json.dumps(summary)
    assert summary["saved_preferences"] == {}


def test_handoff_summary_validation_rejects_incomplete_payloads():
    with pytest.raises(ValueError):
        validate_handoff_summary({})
    with pytest.raises(ValueError):
        validate_handoff_summary(
            {
                "customer_requirements": {},
                "saved_preferences": {},
                "properties_discussed": [],
                "reason": "complaint",
                "reason_for_escalation": "complaint",
                "contact_details": None,
                "suggested_next_action": "",
            }
        )


def test_extract_properties_discussed_from_tool_results_is_deduplicated():
    search_result = ToolResult(
        call_id="call-1",
        name="search_properties",
        result={
            "status": "ok",
            "data": {
                "properties": [
                    {
                        "id": 125,
                        "title": "SYNTH-125",
                        "area": {"id": 1, "name": "Bole"},
                        "price_etb": 55_000,
                    }
                ],
                "alternatives": [
                    {
                        "property": {
                            "id": 126,
                            "title": "SYNTH-126",
                            "area": {"id": 2, "name": "Yeka"},
                        }
                    }
                ],
            },
        },
    )
    details_result = ToolResult(
        call_id="call-2",
        name="get_property_details",
        result={
            "status": "ok",
            "data": {
                "property": {
                    "id": 125,
                    "title": "SYNTH-125",
                    "area": {"id": 1, "name": "Bole"},
                    "bedrooms": 2,
                }
            },
        },
    )
    history = [
        LLMToolResultMessage(tool_results=[search_result]),
        LLMToolResultMessage(tool_results=[details_result]),
    ]

    properties = extract_properties_discussed(history)

    assert [item["id"] for item in properties] == [125, 126]
    assert properties[0]["bedrooms"] == 2


def test_handoff_replies_never_claim_human_responded():
    for reason in (
        "explicit_human_request",
        "complaint",
        "legal_or_financial_advice",
        "unanswerable",
        "other",
    ):
        reply = escalation_reply(reason)
        assert reply
        assert claims_human_responded(reply) is False

    assert claims_human_responded("A human agent has responded to you.") is True
    assert claims_human_responded("I connected you to a human agent.") is True
    assert claims_human_responded(
        "Your request was recorded. A human has not responded yet."
    ) is False


@pytest.mark.parametrize(
    "text",
    [
        "Your viewing is confirmed for tomorrow.",
        "I have confirmed your viewing appointment.",
        "Your visit has been scheduled for 10am.",
        "I've booked your viewing.",
    ],
)
def test_viewing_confirmation_claims_are_detected(text):
    assert claims_viewing_confirmed(text) is True


def test_safe_viewing_replies_do_not_claim_confirmation():
    assert claims_viewing_confirmed(VIEWING_REQUEST_SUBMITTED_REPLY) is False
    assert claims_viewing_confirmed(VIEWING_UNCONFIRMED_REPLY) is False
    assert claims_viewing_submitted(VIEWING_REQUEST_SUBMITTED_REPLY) is True
    assert claims_viewing_submitted("Your viewing is confirmed.") is False
    assert claims_viewing_submitted("Your viewing request has been submitted.") is True
    assert claims_viewing_submitted("I can help record a viewing request.") is False
