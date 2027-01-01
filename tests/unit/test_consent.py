from app.consent import (
    LEAD_CONSENT_REQUEST_WORDING,
    is_contact_details_request,
    is_lead_consent_request,
    parse_consent_response,
    pending_consent_wording,
)
from app.llm.client import LLMMessage


def test_canonical_consent_wording_is_recognized():
    assert is_lead_consent_request(LEAD_CONSENT_REQUEST_WORDING) is True
    assert is_lead_consent_request(
        "I need your consent before saving contact details."
    ) is True
    assert is_lead_consent_request(
        "Would you like me to share property details?"
    ) is False
    assert is_lead_consent_request("Hello! How can I help?") is False
    assert is_lead_consent_request(
        "Understood. I won't share or save your contact details."
    ) is False
    assert is_lead_consent_request(
        "What is your phone number so I can save your lead?"
    ) is False


def test_pending_consent_wording_uses_last_assistant_request_exactly():
    wording = "Would you like me to share your phone and email with the agency?"
    history = [
        LLMMessage(role="user", content="Save my details."),
        LLMMessage(role="assistant", content=wording),
        LLMMessage(role="user", content="Actually, wait."),
        LLMMessage(role="assistant", content=wording),
    ]

    assert pending_consent_wording(history) == wording


def test_pending_consent_wording_requires_immediately_prior_assistant():
    history = [
        LLMMessage(role="assistant", content=LEAD_CONSENT_REQUEST_WORDING),
        LLMMessage(role="user", content="Let me ask something else."),
    ]

    assert pending_consent_wording(history) is None
    assert pending_consent_wording([]) is None


def test_pending_consent_wording_ignores_non_consent_assistant_message():
    history = [
        LLMMessage(role="user", content="Find a house."),
        LLMMessage(role="assistant", content="Would you like me to search?"),
    ]

    assert pending_consent_wording(history) is None


def test_granted_consent_responses_are_parsed():
    for message in (
        "Yes.",
        "yes please",
        "Sure, go ahead",
        "I agree",
        "I consent",
        "Yes, but no email please",
        "አዎ",
    ):
        assert parse_consent_response(message) == "granted"


def test_declined_consent_responses_are_parsed():
    for message in (
        "No.",
        "No thanks",
        "I don't consent",
        "I do not agree to share my details",
        "No, do not save my details",
        "I'd rather not",
        "not now",
        "አይ",
    ):
        assert parse_consent_response(message) == "denied"


def test_ambiguous_consent_responses_are_not_guessed():
    for message in ("Maybe later", "What do you need?", "", "   ", "Perhaps"):
        assert parse_consent_response(message) is None


def test_contact_detail_requests_are_recognized():
    for message in (
        "What is your phone number?",
        "Could you share your email address?",
        "Please provide your name and contact details.",
        "May I have your full name?",
        "I'll need your phone number to save this lead.",
    ):
        assert is_contact_details_request(message) is True

    for message in (
        "I saved your contact details.",
        "Here are the property details.",
        "Which area are you interested in?",
        "Your viewing request has been submitted. The agency will contact "
        "you to confirm.",
        "The agency will contact you to confirm your viewing.",
    ):
        assert is_contact_details_request(message) is False
