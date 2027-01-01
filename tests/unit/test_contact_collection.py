from app.consent import LEAD_CONSENT_REQUEST_WORDING
from app.contact_collection import (
    CONTACT_DETAILS_ALREADY_KNOWN,
    CONTACT_REQUEST_FULL_NAME,
    CONTACT_REQUEST_PHONE,
    CONTACT_REQUEST_PHONE_AND_NAME,
    ContactCollectionState,
    analyze_contact_state,
    contact_request_reply,
    format_contact_state_for_prompt,
    is_valid_email,
    is_valid_name,
    is_valid_phone,
    normalize_contact_request_reply,
    requested_contact_fields,
)
from app.llm.client import LLMMessage


def user(content):
    return LLMMessage(role="user", content=content)


def assistant(content):
    return LLMMessage(role="assistant", content=content)


def test_contact_validators_accept_realistic_values():
    assert is_valid_phone("+251 91 123 4567") is True
    assert is_valid_phone("0911223344") is True
    assert is_valid_phone("abc") is False
    assert is_valid_phone("12345") is False
    assert is_valid_phone("2027-01-01") is False
    assert is_valid_phone(None) is False

    assert is_valid_name("Hanna Bekele") is True
    assert is_valid_name("Jean-Luc O'Connor") is True
    assert is_valid_name("Abebe2") is False
    assert is_valid_name("A_B") is False
    assert is_valid_name("   ") is False
    assert is_valid_name(None) is False

    assert is_valid_email("hanna@example.com") is True
    assert is_valid_email("not-an-email") is False
    assert is_valid_email(None) is False


def test_combined_message_extracts_full_name_and_phone_together():
    state = analyze_contact_state(
        [
            user(
                "My name is Hanna Bekele and my phone is "
                "+251 91 123 4567."
            )
        ]
    )

    assert state.name == "Hanna Bekele"
    assert state.phone == "+251 91 123 4567"
    assert state.missing_required_fields == ()
    assert state.is_complete is True
    assert state.invalid_fields == ()


def test_unlabeled_combined_message_extracts_both_details():
    state = analyze_contact_state(
        [user("Hanna Bekele, +251911234567")]
    )

    assert state.name == "Hanna Bekele"
    assert state.phone == "+251911234567"
    assert state.is_complete is True


def test_contact_state_collects_missing_details_across_turns():
    state = analyze_contact_state(
        [
            user("My name is Hanna Bekele."),
            assistant("What's your phone number?"),
            user("+251911234567"),
        ]
    )

    assert state.name == "Hanna Bekele"
    assert state.phone == "+251911234567"
    assert state.is_complete is True
    assert state.last_requested_fields == ("phone",)


def test_contact_state_tracks_invalid_values_until_valid_correction():
    invalid = analyze_contact_state(
        [user("My name is Hanna and my phone is abc.")]
    )

    assert invalid.phone is None
    assert "phone" in invalid.invalid_fields

    corrected = analyze_contact_state(
        [
            user("My name is Hanna and my phone is abc."),
            user("Sorry, my phone is +251911234567."),
        ]
    )
    assert corrected.phone == "+251911234567"
    assert "phone" not in corrected.invalid_fields


def test_contact_state_uses_only_its_own_conversation_messages():
    state_a = analyze_contact_state(
        [user("My name is Hanna Bekele and my phone is +251911234567.")]
    )
    state_b = analyze_contact_state(
        [user("I'm still looking for a house in Yeka.")]
    )

    assert state_a.is_complete is True
    assert state_b.name is None
    assert state_b.phone is None
    assert "Hanna" not in format_contact_state_for_prompt(state_b)


def test_contact_request_wording_asks_for_phone_and_name_together():
    state = ContactCollectionState()

    assert contact_request_reply(state) == CONTACT_REQUEST_PHONE_AND_NAME
    assert "phone number" in CONTACT_REQUEST_PHONE_AND_NAME
    assert "full name" in CONTACT_REQUEST_PHONE_AND_NAME
    assert CONTACT_REQUEST_PHONE_AND_NAME.index("phone") < (
        CONTACT_REQUEST_PHONE_AND_NAME.index("full name")
    )


def test_contact_request_only_asks_for_missing_details():
    assert contact_request_reply(
        ContactCollectionState(phone="+251911234567")
    ) == CONTACT_REQUEST_FULL_NAME
    assert contact_request_reply(
        ContactCollectionState(name="Hanna Bekele")
    ) == CONTACT_REQUEST_PHONE
    assert contact_request_reply(
        ContactCollectionState(
            name="Hanna Bekele",
            phone="+251911234567",
        )
    ) == CONTACT_DETAILS_ALREADY_KNOWN


def test_normalize_contact_request_reply_avoids_repeating_known_details():
    complete = ContactCollectionState(
        name="Hanna Bekele",
        phone="+251911234567",
    )

    assert normalize_contact_request_reply(
        "What's your phone number?",
        complete,
    ) == CONTACT_DETAILS_ALREADY_KNOWN
    assert normalize_contact_request_reply(
        "What's your phone number and full name?",
        ContactCollectionState(),
    ) == CONTACT_REQUEST_PHONE_AND_NAME
    assert normalize_contact_request_reply(
        "What's your full name?",
        ContactCollectionState(name="Hanna Bekele"),
    ) == CONTACT_REQUEST_PHONE
    assert normalize_contact_request_reply(
        "What is your phone number?",
        ContactCollectionState(phone="+251911234567"),
    ) == CONTACT_REQUEST_FULL_NAME


def test_normalize_preserves_canonical_consent_request():
    assert normalize_contact_request_reply(
        LEAD_CONSENT_REQUEST_WORDING,
        ContactCollectionState(),
    ) == LEAD_CONSENT_REQUEST_WORDING


def test_requested_contact_fields_detects_each_field():
    assert requested_contact_fields(
        CONTACT_REQUEST_PHONE_AND_NAME
    ) == ("phone", "name")
    assert requested_contact_fields(CONTACT_REQUEST_PHONE) == ("phone",)
    assert requested_contact_fields(CONTACT_REQUEST_FULL_NAME) == ("name",)
    assert requested_contact_fields("Would you like a viewing?") == ()


def test_prompt_state_instructs_phone_and_name_together():
    prompt = format_contact_state_for_prompt(ContactCollectionState())

    assert "- full name: missing" in prompt
    assert "- phone number: missing" in prompt
    assert "phone number and full name together" in prompt


def test_prompt_state_warns_about_invalid_value():
    prompt = format_contact_state_for_prompt(
        ContactCollectionState(
            name="Hanna Bekele",
            invalid_fields=("phone",),
        )
    )

    assert "recently provided phone or email was invalid" in prompt
    assert "ask only for the missing phone number" in prompt
