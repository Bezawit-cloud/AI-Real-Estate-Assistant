from app.contact_collection import ContactCollectionState
from app.conversation_summary import (
    build_conversation_summary,
    extract_pending_questions,
    render_conversation_summary,
)
from app.llm.client import (
    LLMMessage,
    LLMToolCallMessage,
    LLMToolResultMessage,
    ToolCall,
    ToolResult,
)
from app.preferences import PreferenceValues


def user(content):
    return LLMMessage(role="user", content=content)


def assistant(content):
    return LLMMessage(role="assistant", content=content)


def property_tool_messages():
    return [
        LLMToolCallMessage(
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="search_properties",
                    arguments={"area": "Bole"},
                )
            ]
        ),
        LLMToolResultMessage(
            tool_results=[
                ToolResult(
                    call_id="call-1",
                    name="search_properties",
                    result={
                        "status": "ok",
                        "data": {
                            "properties": [
                                {
                                    "id": 346,
                                    "title": "SYNTH-001 | 2-bedroom apartment",
                                    "listing_type": "rent",
                                    "property_type": "apartment",
                                    "area": "Bole",
                                    "price_etb": 55_000,
                                    "bedrooms": 2,
                                    "bathrooms": 2,
                                }
                            ]
                        },
                    },
                )
            ]
        ),
    ]


def test_summary_preserves_requirements_temporary_context_and_pending_items():
    messages = [
        user(
            "I'm frustrated. I need a rental apartment in Bole under 50,000 "
            "ETB with 2 bedrooms, 2 bathrooms, parking and a balcony. "
            "I prefer a quiet place."
        ),
        assistant(
            "I can see this is stressful. Would you like me to arrange a "
            "viewing?"
        ),
        user("For this weekend only, I could also consider Yeka."),
        *property_tool_messages(),
        assistant("Would you like me to arrange a viewing?"),
    ]
    preferences = PreferenceValues(
        area="Bole",
        listing_type="rent",
        property_type="apartment",
        bedrooms=2,
        max_budget_etb=50_000,
    )

    summary = build_conversation_summary(messages, preferences=preferences)
    rendered = summary.render()

    assert summary.confirmed_preferences["location"] == "Bole"
    assert summary.confirmed_preferences["budget"] == "up to 50000 ETB"
    assert summary.confirmed_preferences["bedrooms"] == 2
    assert "bathrooms: 2" in summary.additional_requirements
    assert "amenities: parking, balcony" in summary.additional_requirements
    assert "I prefer a quiet place" in summary.explicit_preferences
    assert any(
        "weekend" in item.lower() for item in summary.temporary_context
    )
    assert any("viewing" in item.lower() for item in summary.pending_questions)
    assert any("viewing" in item.lower() for item in summary.pending_actions)
    assert summary.properties_discussed[0]["id"] == 346
    assert "property 346" in rendered
    assert "SYNTH-001 | 2-bedroom apartment" in rendered
    assert "Additional requirements:" in rendered
    assert "Temporary context (do not treat as long-term):" in rendered


def test_summary_prefers_latest_trusted_preferences_over_old_history():
    messages = [
        user("I need a rental apartment in Bole under 50,000 ETB."),
        assistant("Here are some matches in Bole."),
        user("Actually I meant Yeka, not Bole."),
        assistant("Updated to Yeka."),
    ]

    derived = build_conversation_summary(messages)
    assert derived.confirmed_preferences["location"] == "Yeka"

    trusted = build_conversation_summary(
        messages,
        preferences=PreferenceValues(
            area="Yeka",
            listing_type="rent",
            property_type="apartment",
            max_budget_etb=50_000,
        ),
    )
    rendered = trusted.render()
    assert "- location: Yeka" in rendered
    assert "- location: Bole" not in rendered


def test_temporary_preferences_are_not_summarized_as_permanent():
    messages = [
        user("For now I need a 2 bedroom apartment in Bole under 40k."),
        assistant("I can look for that."),
    ]

    summary = build_conversation_summary(messages)

    assert summary.confirmed_preferences == {}
    assert any(
        "area: Bole" in item or "Bole" in item
        for item in summary.temporary_context
    )
    rendered = summary.render()
    assert "Confirmed preferences" not in rendered
    assert "Temporary context (do not treat as long-term):" in rendered


def test_summary_includes_contact_validation_pending_action():
    summary = build_conversation_summary(
        [user("My name is Hanna and my phone is abc.")],
        contact_state=ContactCollectionState(
            name="Hanna",
            invalid_fields=("phone",),
        ),
    )

    assert any(
        "validate contact details" in item
        for item in summary.pending_actions
    )


def test_summary_redacts_contact_details_in_explicit_preferences():
    summary = build_conversation_summary(
        [
            user(
                "I prefer to be contacted at hanna@example.com or "
                "+251911234567."
            )
        ]
    )

    rendered = summary.render()
    assert "hanna@example.com" not in rendered
    assert "+251911234567" not in rendered


def test_pending_question_extraction_returns_none_when_no_question():
    assert extract_pending_questions(
        [user("Hi."), assistant("Hello, how can I help?")]
    ) == (
        "Hello, how can I help?",
    )
    assert extract_pending_questions(
        [user("Hi."), assistant("I can help with that.")]
    ) == ()
    assert extract_pending_questions([]) == ()


def test_empty_summary_renders_empty_string():
    assert render_conversation_summary([user("Hello.")]) == ""


def test_latest_state_supersedes_summarized_requirements_and_amenities():
    dropped = [
        user(
            "I need a rental apartment in Bole with 2 bathrooms, parking "
            "and a balcony."
        ),
        assistant("Got it."),
    ]
    state = [
        *dropped,
        user(
            "Actually I need 1 bathroom, and remove the parking and balcony "
            "requirements."
        ),
    ]

    summary = build_conversation_summary(dropped, state_messages=state)

    assert "bathrooms: 1" in summary.additional_requirements
    assert "bathrooms: 2" not in summary.additional_requirements
    assert not any(
        item.startswith("amenities:") or item.startswith("avoid amenities:")
        for item in summary.additional_requirements
    )


def test_amenity_removal_does_not_become_avoidance():
    summary = build_conversation_summary(
        [user("Parking and a balcony are must-haves.")],
        state_messages=[
            user("Parking and a balcony are must-haves."),
            user("I don't need parking anymore."),
        ],
    )

    assert "amenities: balcony" in summary.additional_requirements
    assert not any(
        "parking" in item for item in summary.additional_requirements
    )
