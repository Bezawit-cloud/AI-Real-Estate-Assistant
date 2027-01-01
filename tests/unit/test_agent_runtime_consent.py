"""Unit tests for consent-gated lead capture in the agent runtime."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from app.agent.action_tools import (
    SAVE_CUSTOMER_LEAD_TOOL,
    SaveCustomerLeadArgs,
    build_action_tool_registry,
)
from app.agent import runtime
from app.agent.runtime import run_agent
from app.agent.tools import (
    RegisteredTool,
    ToolContext,
    ToolExecutionError,
    ToolRegistry,
)
from app.consent import (
    LEAD_CONSENT_REFUSAL_REPLY,
    LEAD_CONSENT_REQUEST_WORDING,
)
from app.contact_collection import (
    CONTACT_DETAILS_ALREADY_KNOWN,
    CONTACT_REQUEST_FULL_NAME,
    CONTACT_REQUEST_PHONE,
    CONTACT_REQUEST_PHONE_AND_NAME,
)
from app.db.actions import LEAD_CAPTURE_PURPOSE
from app.llm.client import LLMMessage, LLMResponse, ToolCall
from app.llm.fake import FakeLLMClient
from app.preferences import PreferenceValues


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


class _ConsentStore:
    def __init__(self) -> None:
        self.messages: dict[str, list] = {}
        self.preferences: dict[str, PreferenceValues] = {}
        self.consents: list[dict] = []
        self.traces: dict[str, dict] = {}
        self._trace_counter = 0
        self._consent_counter = 0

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

    def record_consent(
        self,
        session,
        *,
        conversation_id,
        purpose,
        wording_shown,
        granted,
    ):
        self._consent_counter += 1
        row = {
            "id": self._consent_counter,
            "conversation_id": conversation_id,
            "purpose": purpose,
            "wording_shown": wording_shown,
            "granted": granted,
        }
        self.consents.append(row)
        return SimpleNamespace(**row)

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


@pytest.fixture()
def consent_store(monkeypatch):
    store = _ConsentStore()
    monkeypatch.setattr(runtime, "load_messages", store.load_messages)
    monkeypatch.setattr(runtime, "append_message", store.append_message)
    monkeypatch.setattr(runtime, "create_turn_trace", store.create_turn_trace)
    monkeypatch.setattr(runtime, "finish_turn_trace", store.finish_turn_trace)
    monkeypatch.setattr(runtime, "load_preferences", store.load_preferences)
    monkeypatch.setattr(runtime, "save_preferences", store.save_preferences)
    monkeypatch.setattr(runtime, "record_consent", store.record_consent)
    monkeypatch.setattr(
        runtime,
        "get_latest_consent",
        store.get_latest_consent,
    )
    return store


def session_factory():
    return _FakeSession()


def text_response(content):
    return LLMResponse(content=content, model="fake-model")


def tool_response(*calls):
    return LLMResponse(content="", model="fake-model", tool_calls=list(calls))


class _SaveLeadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    phone: str | None = None
    email: str | None = None
    property_id: int | None = None


def save_lead_registry(contexts, successful):
    def handler(arguments, context):
        contexts.append(context)
        if context.consent_id is None:
            raise ToolExecutionError(
                code="consent_required",
                message="Consent is required before saving a lead.",
            )
        successful.append(arguments)
        return {"lead_id": 1, "status": "new", "duplicate": False}

    registry = ToolRegistry(allowed_tools={SAVE_CUSTOMER_LEAD_TOOL})
    registry.register(
        RegisteredTool(
            name=SAVE_CUSTOMER_LEAD_TOOL,
            description="Save a consented lead.",
            arguments_model=_SaveLeadArgs,
            handler=handler,
        )
    )
    return registry


def save_lead_call(call_id="call-save"):
    return ToolCall(
        id=call_id,
        name=SAVE_CUSTOMER_LEAD_TOOL,
        arguments={
            "name": "Abebe",
            "phone": "+251911234567",
        },
    )


def test_runtime_requests_canonical_consent_before_retrying_lead(
    consent_store,
):
    contexts = []
    successful = []
    first_client = FakeLLMClient(
        [
            tool_response(save_lead_call()),
            text_response("I need your consent before saving your details."),
        ]
    )

    first = run_agent(
        "conv-grant",
        "Please save my details. My name is Abebe and my phone is "
        "+251911234567.",
        client=first_client,
        session_factory=session_factory,
        tool_registry=save_lead_registry(contexts, successful),
    )

    assert first.outcome == "completed"
    assert first.reply == LEAD_CONSENT_REQUEST_WORDING
    assert len(contexts) == 1
    assert contexts[0].conversation_id == "conv-grant"
    assert contexts[0].consent_id is None
    assert successful == []
    assert consent_store.consents == []
    assert "backend state): not granted." in first_client.requests[0].system_prompt
    assert consent_store.messages["conv-grant"][-1] == LLMMessage(
        role="assistant",
        content=LEAD_CONSENT_REQUEST_WORDING,
    )

    second_client = FakeLLMClient(
        [
            tool_response(save_lead_call("call-save-2")),
            text_response("Your details were saved."),
        ]
    )
    second = run_agent(
        "conv-grant",
        "Yes.",
        client=second_client,
        session_factory=session_factory,
        tool_registry=save_lead_registry(contexts, successful),
    )

    assert second.outcome == "completed"
    assert second.reply == "Your details were saved."
    assert consent_store.consents == [
        {
            "id": 1,
            "conversation_id": "conv-grant",
            "purpose": LEAD_CAPTURE_PURPOSE,
            "wording_shown": LEAD_CONSENT_REQUEST_WORDING,
            "granted": True,
        }
    ]
    assert contexts[-1].consent_id == 1
    assert len(successful) == 1
    assert successful[0].name == "Abebe"
    assert "backend state): granted." in second_client.requests[0].system_prompt


def test_runtime_stores_exact_shown_consent_wording(consent_store):
    wording = (
        "Would you like me to share your phone and email with the agency "
        "so they can contact you?"
    )
    consent_store.messages["conv-exact"] = [
        LLMMessage(role="user", content="Save my details."),
        LLMMessage(role="assistant", content=wording),
    ]
    fake = FakeLLMClient([text_response("Thank you.")])

    result = run_agent(
        "conv-exact",
        "Yes, please share them.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert consent_store.consents == [
        {
            "id": 1,
            "conversation_id": "conv-exact",
            "purpose": LEAD_CAPTURE_PURPOSE,
            "wording_shown": wording,
            "granted": True,
        }
    ]


def test_runtime_records_refusal_and_does_not_call_model_or_store_contact(
    consent_store,
):
    consent_store.messages["conv-decline"] = [
        LLMMessage(role="user", content="Save my details."),
        LLMMessage(role="assistant", content=LEAD_CONSENT_REQUEST_WORDING),
    ]
    contexts = []
    successful = []
    fake = FakeLLMClient([])

    result = run_agent(
        "conv-decline",
        "No, thank you.",
        client=fake,
        session_factory=session_factory,
        tool_registry=save_lead_registry(contexts, successful),
    )

    assert result.outcome == "completed"
    assert result.reply == LEAD_CONSENT_REFUSAL_REPLY
    assert fake.requests == []
    assert contexts == []
    assert successful == []
    assert consent_store.consents == [
        {
            "id": 1,
            "conversation_id": "conv-decline",
            "purpose": LEAD_CAPTURE_PURPOSE,
            "wording_shown": LEAD_CONSENT_REQUEST_WORDING,
            "granted": False,
        }
    ]
    assert consent_store.messages["conv-decline"][-1] == LLMMessage(
        role="assistant",
        content=LEAD_CONSENT_REFUSAL_REPLY,
    )
    trace = consent_store.traces[result.trace_id]
    assert [item["code"] for item in trace["errors"]] == [
        "lead_consent",
        "consent_refused",
    ]


def test_yes_without_a_consent_request_does_not_grant_consent(
    consent_store,
):
    fake = FakeLLMClient([text_response("How can I help?")])

    result = run_agent(
        "conv-unprompted",
        "Yes.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert consent_store.consents == []
    assert "backend state): not granted." in fake.requests[0].system_prompt


def test_yes_after_a_non_consent_question_does_not_grant_consent(
    consent_store,
):
    consent_store.messages["conv-property-question"] = [
        LLMMessage(role="user", content="Find a house."),
        LLMMessage(
            role="assistant",
            content="Would you like me to share property details?",
        ),
    ]
    fake = FakeLLMClient([text_response("Great.")])

    run_agent(
        "conv-property-question",
        "Yes.",
        client=fake,
        session_factory=session_factory,
    )

    assert consent_store.consents == []
    assert "backend state): not granted." in fake.requests[0].system_prompt


def test_model_text_claiming_consent_does_not_grant_consent(consent_store):
    fake = FakeLLMClient(
        [text_response("I have your consent and saved your contact details.")]
    )

    result = run_agent(
        "conv-model-claim",
        "Save my details: Abebe, +251911234567.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert consent_store.consents == []
    assert "backend state): not granted." in fake.requests[0].system_prompt


def test_model_cannot_pass_consent_fields_to_save_customer_lead(consent_store):
    def forbidden_session():
        raise AssertionError("database must not be opened for invalid arguments")

    registry = build_action_tool_registry(session_factory=forbidden_session)
    fake = FakeLLMClient(
        [
            tool_response(
                ToolCall(
                    id="call-bypass",
                    name=SAVE_CUSTOMER_LEAD_TOOL,
                    arguments={
                        "name": "Abebe",
                        "phone": "+251911234567",
                        "consent_confirmed": True,
                    },
                )
            ),
            text_response("I still need trusted consent."),
        ]
    )

    result = run_agent(
        "conv-bypass",
        "Save my details.",
        client=fake,
        session_factory=session_factory,
        tool_registry=registry,
    )

    assert result.outcome == "completed"
    assert consent_store.consents == []
    trace = consent_store.traces[result.trace_id]
    assert trace["errors"][0]["code"] == "invalid_arguments"


@pytest.mark.parametrize(
    "extra",
    [
        {"status": "qualified"},
        {"consent_id": 1},
        {"conversation_id": "conv-other"},
        {"do_not_contact": True},
    ],
)
def test_model_cannot_set_lead_status_or_trusted_fields(extra):
    with pytest.raises(ValidationError):
        SaveCustomerLeadArgs(
            name="Abebe",
            phone="+251911234567",
            **extra,
        )


def test_recorded_refusal_overrides_old_consent_and_external_context(
    consent_store,
):
    consent_store.record_consent(
        None,
        conversation_id="conv-refused-then-ask",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    consent_store.messages["conv-refused-then-ask"] = [
        LLMMessage(role="user", content="Save my details."),
        LLMMessage(role="assistant", content=LEAD_CONSENT_REQUEST_WORDING),
    ]

    declined = run_agent(
        "conv-refused-then-ask",
        "No.",
        client=FakeLLMClient([]),
        session_factory=session_factory,
        context=ToolContext(consent_id=1),
    )

    assert declined.reply == LEAD_CONSENT_REFUSAL_REPLY
    assert consent_store.consents[-1]["granted"] is False
    assert consent_store.consents[-1]["id"] == 2

    contexts = []
    successful = []
    fake = FakeLLMClient(
        [
            tool_response(save_lead_call()),
            text_response("I still need consent."),
        ]
    )
    result = run_agent(
        "conv-refused-then-ask",
        "Please save my details.",
        client=fake,
        session_factory=session_factory,
        tool_registry=save_lead_registry(contexts, successful),
        context=ToolContext(consent_id=1),
    )

    assert contexts[0].consent_id is None
    assert successful == []
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    assert "backend state): not granted." in fake.requests[0].system_prompt


def test_consent_is_isolated_per_conversation(consent_store):
    consent_store.record_consent(
        None,
        conversation_id="conv-a",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    contexts = []
    successful = []
    fake = FakeLLMClient(
        [
            tool_response(save_lead_call()),
            text_response("I need consent."),
        ]
    )

    result = run_agent(
        "conv-b",
        "Save my details.",
        client=fake,
        session_factory=session_factory,
        tool_registry=save_lead_registry(contexts, successful),
    )

    assert contexts[0].consent_id is None
    assert successful == []
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    assert "backend state): not granted." in fake.requests[0].system_prompt
    assert [row["conversation_id"] for row in consent_store.consents] == [
        "conv-a"
    ]


def test_runtime_requires_consent_before_collecting_contact_details(
    consent_store,
):
    fake = FakeLLMClient(
        [text_response("What is your phone number so I can save your lead?")]
    )

    result = run_agent(
        "conv-collect-before-consent",
        "I want to buy an apartment.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.outcome == "completed"
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    assert consent_store.consents == []
    assert consent_store.messages["conv-collect-before-consent"][-1] == (
        LLMMessage(role="assistant", content=LEAD_CONSENT_REQUEST_WORDING)
    )


def test_assistant_can_request_contact_details_after_recorded_consent(
    consent_store,
):
    consent_store.record_consent(
        None,
        conversation_id="conv-collect-after-consent",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    fake = FakeLLMClient(
        [text_response("What is your phone number so I can save your lead?")]
    )

    result = run_agent(
        "conv-collect-after-consent",
        "I want to buy an apartment.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.reply == CONTACT_REQUEST_PHONE_AND_NAME
    assert "phone number" in result.reply
    assert "full name" in result.reply
    assert "backend state): granted." in fake.requests[0].system_prompt
    assert "Trusted contact collection state" in fake.requests[0].system_prompt


def test_max_iterations_after_blocked_lead_still_asks_for_consent(
    consent_store,
):
    contexts = []
    successful = []
    fake = FakeLLMClient(
        [
            tool_response(save_lead_call("call-1")),
            tool_response(save_lead_call("call-2")),
        ]
    )

    result = run_agent(
        "conv-consent-max",
        "Save my details.",
        client=fake,
        session_factory=session_factory,
        tool_registry=save_lead_registry(contexts, successful),
        max_iterations=2,
    )

    assert result.outcome == "max_iterations"
    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    assert successful == []
    assert consent_store.consents == []
    assert consent_store.messages["conv-consent-max"][-1] == LLMMessage(
        role="assistant",
        content=LEAD_CONSENT_REQUEST_WORDING,
    )


def test_context_consent_from_another_conversation_is_not_reported_as_granted(
    consent_store,
):
    fake = FakeLLMClient([text_response("How can I help?")])

    run_agent(
        "conv-context-mismatch",
        "Hello",
        client=fake,
        session_factory=session_factory,
        context=ToolContext(
            consent_id=42,
            conversation_id="conv-context-other",
        ),
    )

    assert "backend state): not granted." in fake.requests[0].system_prompt


def test_runtime_after_consent_asks_phone_and_full_name_together(
    consent_store,
):
    consent_store.record_consent(
        None,
        conversation_id="conv-contact-combined",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    fake = FakeLLMClient(
        [text_response("What is your phone number so I can save your lead?")]
    )

    result = run_agent(
        "conv-contact-combined",
        "Please help me save my details.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.reply == CONTACT_REQUEST_PHONE_AND_NAME
    prompt = fake.requests[0].system_prompt
    assert "- full name: missing" in prompt
    assert "- phone number: missing" in prompt
    assert "phone number and full name together" in prompt


def test_runtime_asks_only_for_missing_full_name_when_phone_known(
    consent_store,
):
    consent_store.record_consent(
        None,
        conversation_id="conv-contact-name-missing",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    consent_store.messages["conv-contact-name-missing"] = [
        LLMMessage(
            role="user",
            content="My phone number is +251911234567.",
        ),
    ]
    fake = FakeLLMClient(
        [text_response("What's your phone number and full name?")]
    )

    result = run_agent(
        "conv-contact-name-missing",
        "Okay, please continue.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.reply == CONTACT_REQUEST_FULL_NAME
    assert "full name" in result.reply
    assert "phone" not in result.reply.lower()
    prompt = fake.requests[0].system_prompt
    assert "- full name: missing" in prompt
    assert "- phone number: +251911234567" in prompt
    assert "ask only for the missing full name" in prompt


def test_runtime_asks_only_for_missing_phone_when_name_known(
    consent_store,
):
    consent_store.record_consent(
        None,
        conversation_id="conv-contact-phone-missing",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    consent_store.messages["conv-contact-phone-missing"] = [
        LLMMessage(role="user", content="My name is Hanna Bekele."),
    ]
    fake = FakeLLMClient(
        [text_response("What's your phone number and full name?")]
    )

    result = run_agent(
        "conv-contact-phone-missing",
        "Okay, please continue.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.reply == CONTACT_REQUEST_PHONE
    assert "phone number" in result.reply
    assert "full name" not in result.reply
    prompt = fake.requests[0].system_prompt
    assert "- full name: Hanna Bekele" in prompt
    assert "- phone number: missing" in prompt
    assert "ask only for the missing phone number" in prompt


def test_runtime_does_not_repeat_contact_question_when_details_known(
    consent_store,
):
    consent_store.record_consent(
        None,
        conversation_id="conv-contact-known",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    consent_store.messages["conv-contact-known"] = [
        LLMMessage(
            role="user",
            content=(
                "My name is Hanna Bekele and my phone number is "
                "+251911234567."
            ),
        ),
        LLMMessage(
            role="assistant",
            content="Thank you, I have your contact details.",
        ),
    ]
    fake = FakeLLMClient(
        [text_response("What is your phone number?")]
    )

    result = run_agent(
        "conv-contact-known",
        "That's all for now, thanks.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.reply == CONTACT_DETAILS_ALREADY_KNOWN
    assert "?" not in result.reply
    assert "do not ask for them again" in fake.requests[0].system_prompt


def test_runtime_blocks_combined_contact_request_before_consent(
    consent_store,
):
    fake = FakeLLMClient(
        [
            text_response(
                "Please share your phone number and full name so the agency "
                "can follow up."
            )
        ]
    )

    result = run_agent(
        "conv-contact-before-consent",
        "I want to buy an apartment.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.reply == LEAD_CONSENT_REQUEST_WORDING
    assert consent_store.consents == []
    assert "backend state): not granted." in fake.requests[0].system_prompt


def test_runtime_prompts_validation_for_invalid_contact_value(
    consent_store,
):
    consent_store.record_consent(
        None,
        conversation_id="conv-contact-invalid",
        purpose=LEAD_CAPTURE_PURPOSE,
        wording_shown=LEAD_CONSENT_REQUEST_WORDING,
        granted=True,
    )
    consent_store.messages["conv-contact-invalid"] = [
        LLMMessage(
            role="user",
            content="My name is Hanna Bekele and my phone is abc.",
        ),
    ]
    fake = FakeLLMClient(
        [text_response("What is your phone number?")]
    )

    result = run_agent(
        "conv-contact-invalid",
        "Please continue.",
        client=fake,
        session_factory=session_factory,
    )

    assert result.reply == CONTACT_REQUEST_PHONE
    prompt = fake.requests[0].system_prompt
    assert "recently provided phone or email was invalid" in prompt
    assert "- full name: Hanna Bekele" in prompt
    assert "- phone number: missing" in prompt
