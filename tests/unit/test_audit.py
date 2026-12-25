"""Unit tests for the read-only conversation audit helpers."""

from __future__ import annotations

from scripts import inspect_conversation as inspect_script

from app.audit import (
    mask_email,
    mask_name,
    mask_phone,
    render_conversation_audit,
    render_conversation_list,
)


def test_contact_masks_never_return_raw_values():
    assert mask_name("  Abebe   Tesfaye ") == "A***"
    assert mask_name("Hanna") == "H***"
    assert mask_name("   ") is None
    assert mask_name(None) is None

    assert mask_phone("+251 911 234 567") == "***567"
    assert mask_phone("12") == "***"
    assert mask_phone("no digits") == "***"
    assert mask_phone(None) is None

    assert mask_email("abebe@example.com") == "***@***"
    assert mask_email("  ") is None
    assert mask_email(None) is None


def test_rendering_missing_conversation_is_explicit():
    rendered = render_conversation_audit(
        {
            "conversation_id": "missing",
            "conversation_found": False,
            "conversation": None,
            "messages": [],
            "preferences": None,
            "preference_updates": [],
            "consents": [],
            "leads": [],
            "viewing_requests": [],
            "handoffs": [],
        }
    )

    assert "Conversation audit: missing" in rendered
    assert "Conversation not found." in rendered


def test_rendering_conversation_list_handles_empty_and_non_empty():
    assert render_conversation_list([]) == "No conversations found."

    rendered = render_conversation_list(
        [
            {
                "id": "conv-1",
                "message_count": 4,
                "has_preferences": True,
                "consent_count": 1,
                "lead_count": 1,
                "viewing_request_count": 1,
                "handoff_count": 1,
                "updated_at": "2026-12-25T10:00:00+00:00",
            }
        ]
    )

    assert "conv-1 | 4 | yes | 1 | 1 | 1 | 1 |" in rendered


def test_inspect_script_argument_defaults_and_options():
    defaults = inspect_script._parse_args([])
    assert defaults.conversation_id is None
    assert defaults.limit == 20
    assert defaults.json is False

    options = inspect_script._parse_args(
        ["--conversation-id", "conv-1", "--limit", "5", "--json"]
    )
    assert options.conversation_id == "conv-1"
    assert options.limit == 5
    assert options.json is True


def test_inspect_script_main_rejects_non_positive_limit():
    try:
        inspect_script.main(["--limit", "0"])
    except SystemExit as exc:
        assert "--limit" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("main should reject --limit 0")


def test_inspect_script_main_routes_to_list_and_audit(monkeypatch, capsys):
    calls: list[tuple[str, tuple, dict]] = []

    def fake_list(*, limit, as_json):
        calls.append(("list", (), {"limit": limit, "as_json": as_json}))
        return "listed"

    def fake_audit(conversation_id, *, as_json):
        calls.append(
            (
                "audit",
                (conversation_id,),
                {"as_json": as_json},
            )
        )
        return "audited"

    monkeypatch.setattr(inspect_script, "list_conversations", fake_list)
    monkeypatch.setattr(inspect_script, "inspect_conversation", fake_audit)

    assert inspect_script.main([]) == 0
    assert capsys.readouterr().out.strip() == "listed"

    assert (
        inspect_script.main(
            ["--conversation-id", "conv-9", "--json"]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == "audited"

    assert calls == [
        ("list", (), {"limit": 20, "as_json": False}),
        ("audit", ("conv-9",), {"as_json": True}),
    ]
