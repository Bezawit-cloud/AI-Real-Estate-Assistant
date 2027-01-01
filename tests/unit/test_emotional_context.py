import pytest

from app.emotional_context import (
    detect_emotional_context,
    ensure_emotional_acknowledgement,
)


@pytest.mark.parametrize(
    ("message", "category", "acknowledgement"),
    [
        (
            "I'm so frustrated with this house search.",
            "frustration",
            "I understand this has been frustrating.",
        ),
        (
            "I'm really worried about finding a place before the deadline.",
            "stress",
            "I can see this feels stressful.",
        ),
        (
            "I'm disappointed that nothing matched.",
            "disappointment",
            "I'm sorry this has been disappointing.",
        ),
        (
            "I need a rental urgently.",
            "urgency",
            "I understand timing matters here.",
        ),
        (
            "I'm confused about the options.",
            "confusion",
            "I understand this feels confusing.",
        ),
        (
            "We're excited to move to Addis.",
            "excitement",
            "That sounds exciting.",
        ),
        (
            "I got married today and we need a home.",
            "celebration",
            "Congratulations!",
        ),
    ],
)
def test_obvious_emotional_context_is_detected(
    message,
    category,
    acknowledgement,
):
    context = detect_emotional_context(message)

    assert context is not None
    assert context.category == category
    assert context.acknowledgement == acknowledgement
    assert category in context.prompt_note()


def test_neutral_message_has_no_emotional_context():
    assert detect_emotional_context("I need a two bedroom apartment in Bole.") is None
    assert ensure_emotional_acknowledgement("Here are two options.", None) == (
        "Here are two options."
    )


def test_missing_acknowledgement_is_prepended_without_changing_content():
    context = detect_emotional_context("I'm frustrated.")
    reply = "What area would you like to focus on?"

    adjusted = ensure_emotional_acknowledgement(reply, context)

    assert adjusted == (
        "I understand this has been frustrating. "
        "What area would you like to focus on?"
    )


def test_existing_acknowledgement_is_not_duplicated():
    context = detect_emotional_context("I'm frustrated.")
    reply = "I'm sorry this has been frustrating. Let's focus on your search."

    assert ensure_emotional_acknowledgement(reply, context) == reply
