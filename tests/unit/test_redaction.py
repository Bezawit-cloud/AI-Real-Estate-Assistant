from app.util.redaction import redact_text, redact_tool_arguments


def test_redact_text_removes_phone_and_email():
    text = "Call +251 91 123 4567 or email abebe@example.com."

    redacted = redact_text(text)

    assert "+251 91 123 4567" not in redacted
    assert "abebe@example.com" not in redacted
    assert "[redacted-phone]" in redacted
    assert "[redacted-email]" in redacted


def test_redact_text_preserves_ordinary_budget_text():
    text = "Budget is 60,000 ETB and the property is in Bole."

    assert redact_text(text) == text


def test_redact_tool_arguments_redacts_contact_fields_and_text():
    arguments = {
        "area": "Bole",
        "limit": 5,
        "property_id": 346,
        "name": "Abebe",
        "phone": "+251911234567",
        "email": "abebe@example.com",
        "note": "Call me at +251911234567",
        "preferred_time_text": "Saturday at 10",
        "nested": {"phone": "+251911234567"},
    }

    redacted = redact_tool_arguments(arguments)

    assert redacted["area"] == "Bole"
    assert redacted["limit"] == 5
    assert redacted["property_id"] == 346
    assert redacted["name"] == "[redacted]"
    assert redacted["phone"] == "[redacted]"
    assert redacted["email"] == "[redacted]"
    assert redacted["note"] == "[redacted]"
    assert redacted["preferred_time_text"] == "[redacted]"
    assert redacted["nested"]["phone"] == "[redacted]"
