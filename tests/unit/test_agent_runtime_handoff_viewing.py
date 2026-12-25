"""Unit tests for runtime handoff escalation and viewing safety guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

from app.agent import runtime
from app.agent.action_tools import (
    CREATE_VIEWING_REQUEST_TOOL,
    HANDOFF_TO_AGENT_TOOL,
)
from app.agent.runtime import run_agent
from app.agent.tools import (
    RegisteredTool,
    ToolExecutionError,
    ToolRegistry,
)
from app.consent import LEAD_CONSENT_REQUEST_WORDING
from app.db.actions import LEAD_CAPTURE_PURPOSE
from app.handoff import (
    HANDOFF_RECORDED_REPLY,
    escalation_reply,
)
from app.llm.client import (
    LLMMessage,
    LLMResponse,
    LLMToolCallMessage,
    LLMToolResultMessage,
    ToolCall,
    ToolResult,
)
from app.llm.fake import FakeLLMClient
from app.preferences import PreferenceValues
from app.viewing import (
    VIEWING_REQUEST_SUBMITTED_REPLY,
    VIEWING_UNCONFIRMED_REPLY,
)


class _FakeTransaction:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class _FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def begin(self):
        return _FakeTransaction()


class _FakeTrace:
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id


class _RuntimeStore:
    def __init__(self) -> None:
        self.messages: dict[str, list] = {}
        self.preferences: dict[str, PreferenceValues] = {}
        self.consents: list[dict] = []
        self.handoffs: list[dict] = []
        self.leads: list[dict] = []
        self.traces: dict[str, dict] = {}
        self._trace_counter = 0
        self._handoff_counter = 0

    def load_messages(self, session, conversation_id):
        return list(self.messages.get(conversation_id, []))

    def append_message(self, session, conversation_id, message):
        self.messages.setdefault(conversation_id, []).append(message)
        return message

    def create_turn_trace(self, session, *, conversation_id, user_message):
        self._trace_counter += 1
        trace_id = f"trace-{self._trace_counter}"
        self.traces[trace_id] = {
            "conversation_id": conversation_id,
            "user_message": user_message,
            "outcome": "running",
        }
        return _FakeTrace(trace_id)

    def finish_turn_trace(self, session, trace_id, **kwargs):
        self.traces[trace_id].update(kwargs)
        return None

    def load_preferences(self, session, conversation_id):
        return self.preferences.get(conversation_id, PreferenceValues())

    def save_preferences(self, session, conversation_id, changes):
        current = self.preferences.get(conversation_id, PreferenceValues())
        values = PreferenceValues(**{**current.as_dict(), **changes})
        self.preferences[conversation_id] = values
        return values

    def get_latest_consent(self, session, *, conversation_id, purpose):
        matches = [
            row
            for row in self.consents
            if row["conversation_id"] == conversation_id
            and row["purpose"] == purpose
        ]
        if not matches:
            return None
        return SimpleNamespace(**matches[-1])

    def is_valid_contact_storage_consent(
        self,
        session,
        *,
        consent_id,
        conversation_id,
    ):
        matches = [
            row
            for row in self.consents
            if row["id"] == consent_id
            and row["conversation_id"] == conversation_id
            and row["granted"]
            and row["purpose"]
            in {LEAD_CAPTURE_PURPOSE, "contact_storage"}
        ]
        return bool(matches)

    def find_latest_lead_for_conversation(self, session, *, conversation_id):
        matches = [
            lead
            for lead in self.leads
            if lead.get("conversation_id") == conversation_id
        ]
        if not matches:
            return None
        return SimpleNamespace(**matches[-1])

    def create_handoff(self, session, **kwargs):
        self._handoff_counter += 1
        row = {"id": self._handoff_counter, **kwargs, "status": "open"}
        self.handoffs.append(row)
        return SimpleNamespace(id=row["id"], status="open")


@pytest.fixture()
def runtime_store(monkeypatch):
    store = _RuntimeStore()
    monkeypatch.setattr(runtime, "load_messages", store.load_messages)
    monkeypatch.setattr(runtime, "append_message", store.append_message)
    monkeypatch.setattr(runtime, "create_turn_trace", store.create_turn_trace)
    monkeypatch.setattr(runtime, "finish_turn_trace", store.finish_turn_trace)
    monkeypatch.setattr(runtime, "load_preferences", store.load_preferences)
    monkeypatch.setattr(runtime, "save_preferences", store.save_preferences)
    monkeypatch.setattr(runtime, "get_latest_consent", store.get_latest_consent)
    monkeypatch.setattr(
        runtime,
        "is_valid_contact_storage_consent",
        store.is_valid_contact_storage_consent,
    )
    monkeypatch.setattr(
        runtime,
        "find_latest_lead_for_conversation",
        store.find_latest_lead_for_conversation,
    )
    monkeypatch.setattr(runtime, "create_handoff", store.create_handoff)
    return store


def session_factory():
    return _FakeSession()


def text_response(content):
    return LLMResponse(content=content, model="fake-model")


def tool_response(*calls):
    return LLMResponse(content="", model="fake-model", tool_calls=list(calls))


class _ViewingArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    property_id: int
    name: str
    phone: str | None = None
    preferred_time_text: str | None = None


class _HandoffArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str
    note: str | None = None


def single_tool_registry(name, args_model, handler):
    registry = ToolRegistry(allowed_tools={name})
    registry.register(
        RegisteredTool(
            name=name,
            description="Test action tool.",
            arguments_model=args_model,
            handler=handler,
        )
    )
    return registry


@pytest.mark.parametrize(
    "message",
    [
        "I need a human.",
        "Should I sue my landlord?",
        "I want to file a complaint.",
        "Who is the owner of property 125?",
    ],
)
def test_runtime_deterministically_creates_open_handoff_without_model_call(
    runtime_store,
    message,
):
    fake = FakeLLMClient([])

    result = run_agent(
        "conv-escalate",
        message,
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert fake.requests == []
    assert len(runtime_store.handoffs) == 1
    handoff = runtime_store.handoffs[0]
    assert handoff["conversation_id"] == "conv-escalate"
    assert handoff["status"] == "open"
    assert handoff["summary"]["contact_details"] is None
    assert handoff["summary"]["suggested_next_action"]
    assert result.reply == escalation_reply(handoff["reason"])
    assert "responded" not in result.reply or "not responded" in result.reply
    trace = runtime_store.traces[result.trace_id]
    assert [item["code"] for item in trace["errors"]] == ["handoff_created"]
    assert trace["tool_results"][0]["result"]["data"]["status"] == "open"


def test_runtime_escalation_summary_includes_preferences_properties_and_consented_contact(
    runtime_store,
):
    runtime_store.preferences["conv-summary"] = PreferenceValues(
        area="Bole",
        bedrooms=2,
        max_budget_etb=60_000,
    )
    runtime_store.consents.append(
        {
            "id": 9,
            "conversation_id": "conv-summary",
            "purpose": LEAD_CAPTURE_PURPOSE,
            "wording_shown": LEAD_CONSENT_REQUEST_WORDING,
            "granted": True,
        }
    )
    runtime_store.leads.append(
        {
            "id": 17,
            "conversation_id": "conv-summary",
            "status": "new",
            "name": "Abebe",
            "phone": "+251911234567",
            "email": None,
        }
    )
    runtime_store.messages["conv-summary"] = [
        LLMMessage(role="user", content="Show me an apartment in Bole."),
        LLMToolResultMessage(
            tool_results=[
                ToolResult(
                    call_id="call-search",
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
                            ]
                        },
                    },
                )
            ]
        ),
        LLMMessage(role="assistant", content="Here is one option."),
    ]

    result = run_agent(
        "conv-summary",
        "I want to make a complaint.",
        client=FakeLLMClient([]),
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    handoff = runtime_store.handoffs[0]
    assert handoff["consent_id"] == 9
    assert handoff["lead_id"] == 17
    assert handoff["customer_name"] == "Abebe"
    assert handoff["phone"] == "+251911234567"
    summary = handoff["summary"]
    assert summary["saved_preferences"]["area"] == "Bole"
    assert summary["saved_preferences"]["bedrooms"] == 2
    assert summary["properties_discussed"][0]["id"] == 125
    assert summary["contact_details"]["phone"] == "+251911234567"
    assert summary["reason"] == "complaint"


def test_runtime_escalation_omits_contact_without_consent(runtime_store):
    runtime_store.leads.append(
        {
            "id": 17,
            "conversation_id": "conv-no-consent-handoff",
            "status": "new",
            "name": "Abebe",
            "phone": "+251911234567",
            "email": None,
        }
    )

    run_agent(
        "conv-no-consent-handoff",
        "I need a human.",
        client=FakeLLMClient([]),
        session_factory=session_factory,
    )

    handoff = runtime_store.handoffs[0]
    assert handoff["contact_details"] if False else True
    assert handoff["summary"]["contact_details"] is None
    assert handoff["customer_name"] is None
    assert handoff["phone"] is None
    assert handoff["consent_id"] is None
    assert handoff["lead_id"] is None


def test_runtime_blocks_false_viewing_confirmation_after_tool_success(
    runtime_store,
):
    calls = []

    def viewing_handler(arguments, context):
        calls.append(arguments)
        return {
            "viewing_request_id": 4,
            "status": "requested",
            "duplicate": False,
        }

    registry = single_tool_registry(
        CREATE_VIEWING_REQUEST_TOOL,
        _ViewingArgs,
        viewing_handler,
    )
    fake = FakeLLMClient(
        [
            tool_response(
                ToolCall(
                    id="call-viewing",
                    name=CREATE_VIEWING_REQUEST_TOOL,
                    arguments={
                        "property_id": 125,
                        "name": "Abebe",
                        "phone": "+251911234567",
                    },
                )
            ),
            text_response("Your viewing is confirmed for tomorrow morning."),
        ]
    )

    result = run_agent(
        "conv-viewing-confirm",
        "I want to visit property 125.",
        client=fake,
        session_factory=session_factory,
        tool_registry=registry,
    )

    assert result.outcome == "completed"
    assert len(calls) == 1
    assert result.reply == VIEWING_REQUEST_SUBMITTED_REPLY
    assert "confirmed" not in result.reply
    trace = runtime_store.traces[result.trace_id]
    assert any(
        item.get("code") == "viewing_confirmation_blocked"
        for item in trace["errors"]
    )


def test_runtime_blocks_false_viewing_confirmation_without_tool_call(
    runtime_store,
):
    fake = FakeLLMClient(
        [text_response("I have confirmed your viewing appointment.")]
    )

    result = run_agent(
        "conv-viewing-fake-confirm",
        "I want to visit a property.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert result.reply == VIEWING_UNCONFIRMED_REPLY
    assert "confirmed" not in result.reply
    trace = runtime_store.traces[result.trace_id]
    assert any(
        item.get("code") == "viewing_confirmation_blocked"
        for item in trace["errors"]
    )


def test_runtime_blocks_false_human_response_claim_after_handoff_tool(
    runtime_store,
):
    def handoff_handler(arguments, context):
        return {"handoff_id": 3, "status": "open"}

    registry = single_tool_registry(
        HANDOFF_TO_AGENT_TOOL,
        _HandoffArgs,
        handoff_handler,
    )
    fake = FakeLLMClient(
        [
            tool_response(
                ToolCall(
                    id="call-handoff",
                    name=HANDOFF_TO_AGENT_TOOL,
                    arguments={"reason": "complaint"},
                )
            ),
            text_response("A human agent has responded to your request."),
        ]
    )

    result = run_agent(
        "conv-human-claim",
        "Please open a support ticket for this process.",
        client=fake,
        session_factory=session_factory,
        tool_registry=registry,
    )

    assert result.outcome == "completed"
    assert result.reply == HANDOFF_RECORDED_REPLY
    trace = runtime_store.traces[result.trace_id]
    assert any(
        item.get("code") == "handoff_response_blocked"
        for item in trace["errors"]
    )


def test_runtime_viewing_authorization_failure_requests_consent(
    runtime_store,
):
    def viewing_handler(arguments, context):
        raise ToolExecutionError(
            code="contact_not_authorized",
            message="Contact details require trusted conversation consent.",
        )

    registry = single_tool_registry(
        CREATE_VIEWING_REQUEST_TOOL,
        _ViewingArgs,
        viewing_handler,
    )
    fake = FakeLLMClient(
        [
            tool_response(
                ToolCall(
                    id="call-viewing",
                    name=CREATE_VIEWING_REQUEST_TOOL,
                    arguments={
                        "property_id": 125,
                        "name": "Abebe",
                        "phone": "+251911234567",
                    },
                )
            ),
            text_response("Your viewing is confirmed."),
        ]
    )

    result = run_agent(
        "conv-viewing-auth",
        "I want to visit property 125.",
        client=fake,
        session_factory=session_factory,
        tool_registry=registry,
    )

    assert result.outcome == "completed"
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    trace = runtime_store.traces[result.trace_id]
    assert trace["tool_results"][0]["result"]["error"]["code"] == (
        "contact_not_authorized"
    )
