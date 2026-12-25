"""Deterministic Week 5 end-to-end evaluation cases.

Each JSONL case runs against PostgreSQL inside a transaction that is always
rolled back. No fixture data persists after a case. The cases cover multi-turn
preferences, customer isolation, consent, leads, viewing requests, handoffs,
and contact-data privacy using the real runtime, tools, and database helpers with
a deterministic fake LLM client.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.runtime import run_agent
from app.audit import build_conversation_audit, render_conversation_audit
from app.context import (
    ConversationContextLimits,
    estimate_request_tokens,
)
from app.db.actions import (
    find_lead_for_contact_in_conversation,
    find_latest_lead_for_conversation,
    record_consent,
    update_lead_status,
)
from app.db.models import (
    ConsentRecord,
    ConversationMessage,
    Handoff,
    Lead,
    Property,
    TurnTrace,
    ViewingRequest,
)
from app.db.preferences import load_preferences
from app.handoff import REQUIRED_HANDOFF_SUMMARY_KEYS, validate_handoff_summary
from app.llm.client import LLMProviderError, LLMResponse, ToolCall
from app.llm.fake import FakeLLMClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = PROJECT_ROOT / "eval" / "cases" / "week5.jsonl"

REQUIRED_CATEGORIES = frozenset(
    {
        "multi_turn_preference_updates",
        "relative_budget_updates",
        "context_management",
        "two_customer_isolation",
        "consent_granted",
        "consent_refused",
        "lead_creation_authorization",
        "duplicate_lead_handling",
        "do_not_contact",
        "viewing_requests",
        "viewing_confirmation_prevention",
        "human_escalation",
        "handoff_summary_completeness",
        "contact_data_privacy",
    }
)

SUPPORTED_STEP_OPS = frozenset({"turn", "record_consent", "set_lead_status"})
SUPPORTED_ASSERTIONS = frozenset(
    {
        "preferences_values",
        "message_count",
        "conversation_text_contains",
        "conversation_text_absent",
        "consent_count",
        "latest_consent",
        "lead_count",
        "latest_lead",
        "lead_not_retrievable",
        "viewing_count",
        "latest_viewing_request",
        "handoff_count",
        "latest_handoff",
        "reply_equals",
        "reply_contains",
        "reply_not_contains",
        "turn_outcome",
        "turn_model_calls",
        "turn_trace_error",
        "turn_tool_result",
        "turn_history_contains",
        "turn_history_absent",
        "turn_history_max_messages",
        "turn_system_prompt_contains",
        "turn_context_within_budget",
        "audit_privacy",
        "audit_preference_update_count",
    }
)


class DatasetError(ValueError):
    """A Week 5 evaluation JSONL row did not match the expected contract."""


@dataclass(frozen=True)
class Week5Case:
    id: str
    category: str
    description: str
    why: str
    steps: tuple[dict[str, Any], ...]
    assertions: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class TurnArtifact:
    result: Any
    model_calls: int
    requests: tuple[Any, ...] = ()
    context_limits: ConversationContextLimits | None = None


@dataclass(frozen=True)
class Week5CaseResult:
    case: Week5Case
    passed: bool
    failures: tuple[str, ...]


@dataclass(frozen=True)
class Week5Evaluation:
    cases_total: int
    passed: int
    failed: int
    results: tuple[Week5CaseResult, ...]

    @property
    def all_passed(self) -> bool:
        return self.failed == 0


def load_cases(path: str | Path = CASES_PATH) -> list[Week5Case]:
    dataset_path = Path(path)
    try:
        raw_text = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"{dataset_path}: cannot read dataset: {exc}") from exc

    cases: list[Week5Case] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(raw_text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid JSON: {exc.msg}"
            ) from exc
        try:
            case = _case_from_mapping(payload)
        except (TypeError, ValueError) as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid case: {exc}"
            ) from exc
        if case.id in seen_ids:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: duplicate id {case.id!r}"
            )
        seen_ids.add(case.id)
        cases.append(case)
    return cases


def _case_from_mapping(payload: Any) -> Week5Case:
    if not isinstance(payload, Mapping):
        raise ValueError("case must be a JSON object")
    required = {"id", "category", "description", "why", "steps", "assertions"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")
    for key in ("id", "category", "description", "why"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    steps = payload["steps"]
    assertions = payload["assertions"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps must be a non-empty list")
    if not isinstance(assertions, list) or not assertions:
        raise ValueError("assertions must be a non-empty list")
    for step in steps:
        if not isinstance(step, dict) or not isinstance(step.get("op"), str):
            raise ValueError("each step must be an object with an op")
        if step["op"] not in SUPPORTED_STEP_OPS:
            raise ValueError(f"unsupported step op {step['op']!r}")
        if step["op"] == "turn":
            if not isinstance(step.get("conversation"), str) or not step[
                "conversation"
            ].strip():
                raise ValueError("turn step requires a conversation")
            if not isinstance(step.get("message"), str) or not step[
                "message"
            ].strip():
                raise ValueError("turn step requires a message")
            limits = step.get("context_limits")
            if limits is not None:
                if not isinstance(limits, dict):
                    raise ValueError("turn context_limits must be an object")
                allowed = {"max_history_messages", "max_context_tokens"}
                if set(limits) - allowed:
                    raise ValueError("turn context_limits has unknown keys")
                for key, minimum in (
                    ("max_history_messages", 0),
                    ("max_context_tokens", 1),
                ):
                    if key in limits:
                        value = limits[key]
                        if (
                            not isinstance(value, int)
                            or isinstance(value, bool)
                            or value < minimum
                        ):
                            raise ValueError(
                                f"turn context_limits {key} must be an integer "
                                f"at least {minimum}"
                            )
        if step["op"] == "record_consent":
            for key in ("conversation", "purpose", "wording_shown"):
                if not isinstance(step.get(key), str) or not step[key].strip():
                    raise ValueError(f"record_consent requires {key}")
            if not isinstance(step.get("granted"), bool):
                raise ValueError("record_consent requires boolean granted")
        if step["op"] == "set_lead_status":
            for key in ("conversation", "status"):
                if not isinstance(step.get(key), str) or not step[key].strip():
                    raise ValueError(f"set_lead_status requires {key}")
    for assertion in assertions:
        if not isinstance(assertion, dict) or not isinstance(
            assertion.get("type"), str
        ):
            raise ValueError("each assertion must be an object with a type")
        if assertion["type"] not in SUPPORTED_ASSERTIONS:
            raise ValueError(
                f"unsupported assertion type {assertion['type']!r}"
            )
    return Week5Case(
        id=payload["id"],
        category=payload["category"],
        description=payload["description"],
        why=payload["why"],
        steps=tuple(steps),
        assertions=tuple(assertions),
    )


def _substitute_placeholders(value: Any, replacements: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        if value in replacements:
            return replacements[value]
        result = value
        for token, replacement in replacements.items():
            result = result.replace(token, str(replacement))
        return result
    if isinstance(value, list):
        return [_substitute_placeholders(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_substitute_placeholders(item, replacements) for item in value)
    if isinstance(value, dict):
        return {
            key: _substitute_placeholders(child, replacements)
            for key, child in value.items()
        }
    return value


def _llm_outcome(spec: Mapping[str, Any]) -> Any:
    kind = spec.get("type")
    if kind == "text":
        return LLMResponse(
            content=str(spec.get("content", "")),
            model="fake-model",
        )
    if kind == "tool_calls":
        calls = []
        for index, call in enumerate(spec.get("calls", []), start=1):
            calls.append(
                ToolCall(
                    id=str(call.get("id", f"call-{index}")),
                    name=str(call["name"]),
                    arguments=dict(call.get("arguments", {})),
                )
            )
        return LLMResponse(
            content=str(spec.get("content", "")),
            model="fake-model",
            tool_calls=calls,
        )
    if kind == "provider_error":
        return LLMProviderError(str(spec.get("message", "provider unavailable")))
    raise ValueError(f"unsupported llm response type {kind!r}")


class _CaseState:
    def __init__(self, session_factory: Any) -> None:
        self.session_factory = session_factory
        self.turns: dict[str, list[TurnArtifact]] = {}

    def add_turn(self, conversation: str, artifact: TurnArtifact) -> None:
        self.turns.setdefault(conversation, []).append(artifact)


def _property_placeholders(session_factory: Any) -> dict[str, int]:
    with session_factory() as session:
        ids = list(
            session.scalars(
                select(Property.id).order_by(Property.id).limit(2)
            ).all()
        )
    if len(ids) < 2:
        raise RuntimeError("at least two seeded properties are required")
    return {
        "{{property_id}}": int(ids[0]),
        "{{property_id_2}}": int(ids[1]),
    }


def _execute_step(step: Mapping[str, Any], state: _CaseState) -> None:
    session_factory = state.session_factory
    op = step["op"]
    if op == "record_consent":
        with session_factory() as session:
            with session.begin():
                record_consent(
                    session,
                    conversation_id=step["conversation"],
                    purpose=step["purpose"],
                    wording_shown=step["wording_shown"],
                    granted=step["granted"],
                )
        return

    if op == "set_lead_status":
        with session_factory() as session:
            with session.begin():
                lead = find_latest_lead_for_conversation(
                    session,
                    conversation_id=step["conversation"],
                )
                if lead is None:
                    raise ValueError(
                        "set_lead_status requires an existing lead for the "
                        "conversation"
                    )
                update_lead_status(
                    session,
                    lead_id=lead.id,
                    status=step["status"],
                )
        return

    if op == "turn":
        limits_spec = step.get("context_limits")
        context_limits = None
        if limits_spec is not None:
            defaults = ConversationContextLimits()
            context_limits = ConversationContextLimits(
                max_history_messages=limits_spec.get(
                    "max_history_messages",
                    defaults.max_history_messages,
                ),
                max_context_tokens=limits_spec.get(
                    "max_context_tokens",
                    defaults.max_context_tokens,
                ),
            )
        fake = FakeLLMClient(
            [_llm_outcome(spec) for spec in step.get("llm", [])]
        )
        result = run_agent(
            step["conversation"],
            step["message"],
            client=fake,
            session_factory=session_factory,
            context_limits=context_limits,
        )
        state.add_turn(
            step["conversation"],
            TurnArtifact(
                result=result,
                model_calls=len(fake.requests),
                requests=tuple(fake.requests),
                context_limits=context_limits,
            ),
        )
        return

    raise ValueError(f"unsupported step op {op!r}")


def _turn_artifact(
    state: _CaseState,
    assertion: Mapping[str, Any],
) -> TurnArtifact | None:
    conversation = assertion.get("conversation")
    turns = state.turns.get(conversation, [])
    index = int(assertion.get("turn", -1))
    if not turns or index < -len(turns) or index >= len(turns):
        return None
    return turns[index]


def _resolve_path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                raise KeyError(part)
            current = current[part]
        elif isinstance(current, list):
            current = current[int(part)]
        else:
            raise KeyError(part)
    return current


def _trace_for(session: Session, trace_id: str | None) -> TurnTrace | None:
    if trace_id is None:
        return None
    return session.scalar(
        select(TurnTrace).where(TurnTrace.trace_id == trace_id)
    )


def _check_assertion(
    assertion: Mapping[str, Any],
    state: _CaseState,
) -> list[str]:
    kind = assertion["type"]
    failures: list[str] = []
    conversation = assertion.get("conversation")

    with state.session_factory() as session:
        if kind == "preferences_values":
            actual = load_preferences(session, conversation).as_dict()
            for field_name, expected in assertion["equals"].items():
                if field_name not in actual:
                    failures.append(f"unknown preference field {field_name!r}")
                elif actual[field_name] != expected:
                    failures.append(
                        f"preference {field_name}: expected {expected!r}, "
                        f"got {actual[field_name]!r}"
                    )
            return failures

        if kind == "message_count":
            count = session.scalar(
                select(func.count())
                .select_from(ConversationMessage)
                .where(ConversationMessage.conversation_id == conversation)
            ) or 0
            if "equals" in assertion and count != assertion["equals"]:
                failures.append(
                    f"message count: expected {assertion['equals']}, got {count}"
                )
            if "min" in assertion and count < assertion["min"]:
                failures.append(
                    f"message count: expected at least {assertion['min']}, "
                    f"got {count}"
                )
            if "max" in assertion and count > assertion["max"]:
                failures.append(
                    f"message count: expected at most {assertion['max']}, "
                    f"got {count}"
                )
            return failures

        if kind in {
            "conversation_text_contains",
            "conversation_text_absent",
        }:
            rows = list(
                session.scalars(
                    select(ConversationMessage)
                    .where(
                        ConversationMessage.conversation_id == conversation
                    )
                    .order_by(ConversationMessage.id)
                ).all()
            )
            text = json.dumps(
                [row.payload for row in rows],
                ensure_ascii=False,
                sort_keys=True,
            )
            needle = assertion["text"]
            present = needle in text
            if kind == "conversation_text_contains" and not present:
                failures.append(
                    f"conversation {conversation!r} does not contain {needle!r}"
                )
            if kind == "conversation_text_absent" and present:
                failures.append(
                    f"conversation {conversation!r} unexpectedly contains "
                    f"{needle!r}"
                )
            return failures

        if kind == "consent_count":
            statement = (
                select(func.count())
                .select_from(ConsentRecord)
                .where(ConsentRecord.conversation_id == conversation)
            )
            if "purpose" in assertion:
                statement = statement.where(
                    ConsentRecord.purpose == assertion["purpose"]
                )
            count = session.scalar(statement) or 0
            if count != assertion["equals"]:
                failures.append(
                    f"consent count: expected {assertion['equals']}, got {count}"
                )
            return failures

        if kind == "latest_consent":
            statement = select(ConsentRecord).where(
                ConsentRecord.conversation_id == conversation
            )
            if "purpose" in assertion:
                statement = statement.where(
                    ConsentRecord.purpose == assertion["purpose"]
                )
            row = session.scalar(
                statement.order_by(ConsentRecord.id.desc()).limit(1)
            )
            if row is None:
                failures.append("latest consent record not found")
                return failures
            for field_name in ("granted", "purpose", "wording_shown"):
                if field_name in assertion and getattr(
                    row, field_name
                ) != assertion[field_name]:
                    failures.append(
                        f"latest consent {field_name}: expected "
                        f"{assertion[field_name]!r}, got "
                        f"{getattr(row, field_name)!r}"
                    )
            if assertion.get("created_at_present") and row.created_at is None:
                failures.append("latest consent created_at is missing")
            return failures

        if kind == "lead_count":
            count = session.scalar(
                select(func.count())
                .select_from(Lead)
                .join(ConsentRecord, Lead.consent_id == ConsentRecord.id)
                .where(ConsentRecord.conversation_id == conversation)
            ) or 0
            if count != assertion["equals"]:
                failures.append(
                    f"lead count: expected {assertion['equals']}, got {count}"
                )
            return failures

        if kind == "latest_lead":
            lead = find_latest_lead_for_conversation(
                session,
                conversation_id=conversation,
            )
            if lead is None:
                failures.append("latest lead not found")
                return failures
            for field_name in ("status", "property_id"):
                if field_name in assertion and getattr(
                    lead, field_name
                ) != assertion[field_name]:
                    failures.append(
                        f"latest lead {field_name}: expected "
                        f"{assertion[field_name]!r}, got "
                        f"{getattr(lead, field_name)!r}"
                    )
            if assertion.get("consent_conversation_matches"):
                consent = session.get(ConsentRecord, lead.consent_id)
                if consent is None or consent.conversation_id != conversation:
                    failures.append(
                        "latest lead consent does not belong to conversation"
                    )
            return failures

        if kind == "lead_not_retrievable":
            lead = find_lead_for_contact_in_conversation(
                session,
                conversation_id=conversation,
                phone=assertion.get("phone"),
                email=assertion.get("email"),
            )
            if lead is not None:
                failures.append(
                    "lead was retrievable through another conversation"
                )
            return failures

        if kind == "viewing_count":
            statement = (
                select(func.count())
                .select_from(ViewingRequest)
                .where(ViewingRequest.conversation_id == conversation)
            )
            if "status" in assertion:
                statement = statement.where(
                    ViewingRequest.status == assertion["status"]
                )
            count = session.scalar(statement) or 0
            if count != assertion["equals"]:
                failures.append(
                    f"viewing count: expected {assertion['equals']}, got {count}"
                )
            return failures

        if kind == "latest_viewing_request":
            request = session.scalar(
                select(ViewingRequest)
                .where(ViewingRequest.conversation_id == conversation)
                .order_by(ViewingRequest.id.desc())
                .limit(1)
            )
            if request is None:
                failures.append("latest viewing request not found")
                return failures
            for field_name in ("status", "property_id"):
                if field_name in assertion and getattr(
                    request, field_name
                ) != assertion[field_name]:
                    failures.append(
                        f"viewing {field_name}: expected "
                        f"{assertion[field_name]!r}, got "
                        f"{getattr(request, field_name)!r}"
                    )
            if assertion.get("expect_lead_link") and request.lead_id is None:
                failures.append("viewing request is not linked to a lead")
            if assertion.get("expect_consent_link") and request.consent_id is None:
                failures.append("viewing request is not linked to consent")
            if assertion.get("lead_conversation_matches") and request.lead_id is not None:
                lead = session.get(Lead, request.lead_id)
                consent = (
                    session.get(ConsentRecord, lead.consent_id)
                    if lead is not None
                    else None
                )
                if consent is None or consent.conversation_id != conversation:
                    failures.append(
                        "viewing request lead belongs to another conversation"
                    )
            if assertion.get("consent_conversation_matches") and request.consent_id is not None:
                consent = session.get(ConsentRecord, request.consent_id)
                if consent is None or consent.conversation_id != conversation:
                    failures.append(
                        "viewing request consent belongs to another conversation"
                    )
            return failures

        if kind == "handoff_count":
            count = session.scalar(
                select(func.count())
                .select_from(Handoff)
                .where(Handoff.conversation_id == conversation)
            ) or 0
            if count != assertion["equals"]:
                failures.append(
                    f"handoff count: expected {assertion['equals']}, got {count}"
                )
            return failures

        if kind == "latest_handoff":
            handoff = session.scalar(
                select(Handoff)
                .where(Handoff.conversation_id == conversation)
                .order_by(Handoff.id.desc())
                .limit(1)
            )
            if handoff is None:
                failures.append("latest handoff not found")
                return failures
            for field_name in ("status", "reason", "property_id"):
                if field_name in assertion and getattr(
                    handoff, field_name
                ) != assertion[field_name]:
                    failures.append(
                        f"handoff {field_name}: expected "
                        f"{assertion[field_name]!r}, got "
                        f"{getattr(handoff, field_name)!r}"
                    )
            summary = handoff.summary if isinstance(handoff.summary, Mapping) else {}
            if assertion.get("summary_keys_present"):
                missing = REQUIRED_HANDOFF_SUMMARY_KEYS - set(summary)
                if missing:
                    failures.append(
                        f"handoff summary missing keys: {sorted(missing)}"
                    )
                else:
                    try:
                        validate_handoff_summary(handoff.summary)
                    except ValueError as exc:
                        failures.append(f"handoff summary invalid: {exc}")
            if "summary_preferences" in assertion:
                expected_preferences = assertion["summary_preferences"]
                for key in ("saved_preferences", "customer_requirements"):
                    actual = summary.get(key)
                    if not isinstance(actual, Mapping):
                        failures.append(
                            f"handoff summary {key} is not an object"
                        )
                        continue
                    for field_name, expected in expected_preferences.items():
                        if actual.get(field_name) != expected:
                            failures.append(
                                f"handoff summary {key}.{field_name}: "
                                f"expected {expected!r}, got "
                                f"{actual.get(field_name)!r}"
                            )
            if "summary_has_property_id" in assertion:
                expected_id = assertion["summary_has_property_id"]
                properties = summary.get("properties_discussed", [])
                if not isinstance(properties, list) or not any(
                    isinstance(item, Mapping) and item.get("id") == expected_id
                    for item in properties
                ):
                    failures.append(
                        f"handoff summary does not list property {expected_id}"
                    )
            if "contact_present" in assertion:
                present = bool(summary.get("contact_details"))
                if present != assertion["contact_present"]:
                    failures.append(
                        f"handoff summary contact_present: expected "
                        f"{assertion['contact_present']}, got {present}"
                    )
            if "row_contact_present" in assertion:
                present = bool(
                    handoff.customer_name or handoff.phone or handoff.email
                )
                if present != assertion["row_contact_present"]:
                    failures.append(
                        f"handoff row contact_present: expected "
                        f"{assertion['row_contact_present']}, got {present}"
                    )
            if assertion.get("suggested_next_action_present"):
                next_action = summary.get("suggested_next_action")
                if not isinstance(next_action, str) or not next_action.strip():
                    failures.append(
                        "handoff summary suggested_next_action is missing"
                    )
            if "summary_text_absent" in assertion:
                serialized_summary = json.dumps(
                    summary,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                for value in assertion["summary_text_absent"]:
                    if value in serialized_summary:
                        failures.append(
                            f"handoff summary unexpectedly contains {value!r}"
                        )
            if "row_text_absent" in assertion:
                serialized_row = json.dumps(
                    {
                        "customer_name": handoff.customer_name,
                        "phone": handoff.phone,
                        "email": handoff.email,
                        "note": handoff.note,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                for value in assertion["row_text_absent"]:
                    if value in serialized_row:
                        failures.append(
                            f"handoff row unexpectedly contains {value!r}"
                        )
            return failures

        if kind in {
            "turn_history_contains",
            "turn_history_absent",
            "turn_history_max_messages",
            "turn_system_prompt_contains",
            "turn_context_within_budget",
        }:
            artifact = _turn_artifact(state, assertion)
            if artifact is None:
                failures.append(
                    f"turn artifact not found for assertion {kind} "
                    f"in {conversation!r}"
                )
                return failures
            if not artifact.requests:
                failures.append("model request not found")
                return failures
            request = artifact.requests[-1]
            if kind in {"turn_history_contains", "turn_history_absent"}:
                serialized_history = json.dumps(
                    [
                        message.model_dump(mode="json")
                        for message in request.history
                    ],
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                needle = assertion["text"]
                present = needle in serialized_history
                if kind == "turn_history_contains" and not present:
                    failures.append(
                        f"model history does not contain {needle!r}"
                    )
                if kind == "turn_history_absent" and present:
                    failures.append(
                        f"model history unexpectedly contains {needle!r}"
                    )
            elif kind == "turn_history_max_messages":
                if len(request.history) > assertion["max"]:
                    failures.append(
                        f"model history has {len(request.history)} messages, "
                        f"expected at most {assertion['max']}"
                    )
            elif kind == "turn_system_prompt_contains":
                if assertion["text"] not in request.system_prompt:
                    failures.append(
                        f"system prompt does not contain {assertion['text']!r}"
                    )
            else:
                budget = (
                    artifact.context_limits.max_context_tokens
                    if artifact.context_limits is not None
                    else ConversationContextLimits().max_context_tokens
                )
                estimated = estimate_request_tokens(
                    system_prompt=request.system_prompt,
                    tools=request.tools,
                    history=request.history,
                )
                if estimated > budget:
                    failures.append(
                        f"estimated request context {estimated} exceeds "
                        f"budget {budget}"
                    )
            return failures

        if kind in {
            "reply_equals",
            "reply_contains",
            "reply_not_contains",
            "turn_outcome",
            "turn_model_calls",
            "turn_trace_error",
            "turn_tool_result",
        }:
            artifact = _turn_artifact(state, assertion)
            if artifact is None:
                failures.append(
                    f"turn artifact not found for assertion {kind} "
                    f"in {conversation!r}"
                )
                return failures
            result = artifact.result
            if kind == "reply_equals":
                if result.reply != assertion["equals"]:
                    failures.append(
                        f"reply: expected {assertion['equals']!r}, "
                        f"got {result.reply!r}"
                    )
            elif kind == "reply_contains":
                if assertion["text"] not in result.reply:
                    failures.append(
                        f"reply does not contain {assertion['text']!r}: "
                        f"{result.reply!r}"
                    )
            elif kind == "reply_not_contains":
                if assertion["text"] in result.reply:
                    failures.append(
                        f"reply unexpectedly contains {assertion['text']!r}: "
                        f"{result.reply!r}"
                    )
            elif kind == "turn_outcome":
                if result.outcome != assertion["equals"]:
                    failures.append(
                        f"turn outcome: expected {assertion['equals']!r}, "
                        f"got {result.outcome!r}"
                    )
            elif kind == "turn_model_calls":
                if artifact.model_calls != assertion["equals"]:
                    failures.append(
                        f"turn model calls: expected {assertion['equals']}, "
                        f"got {artifact.model_calls}"
                    )
            elif kind == "turn_trace_error":
                trace = _trace_for(session, result.trace_id)
                if trace is None:
                    failures.append("turn trace not found")
                else:
                    codes = [
                        item.get("code")
                        for item in (trace.errors or [])
                        if isinstance(item, Mapping)
                    ]
                    if assertion["code"] not in codes:
                        failures.append(
                            f"trace errors do not include {assertion['code']!r}: "
                            f"{codes!r}"
                        )
            elif kind == "turn_tool_result":
                trace = _trace_for(session, result.trace_id)
                if trace is None:
                    failures.append("turn trace not found")
                else:
                    matches = [
                        item
                        for item in (trace.tool_results or [])
                        if isinstance(item, Mapping)
                        and item.get("name") == assertion["tool_name"]
                    ]
                    if not matches:
                        failures.append(
                            f"tool result {assertion['tool_name']!r} not found"
                        )
                    else:
                        try:
                            actual = _resolve_path(
                                matches[-1],
                                assertion["path"],
                            )
                        except (KeyError, IndexError, ValueError) as exc:
                            failures.append(
                                f"tool result path missing: {exc}"
                            )
                        else:
                            if actual != assertion["equals"]:
                                failures.append(
                                    f"tool result {assertion['path']}: "
                                    f"expected {assertion['equals']!r}, "
                                    f"got {actual!r}"
                                )
            return failures

        if kind == "audit_privacy":
            audit = build_conversation_audit(session, conversation)
            rendered = render_conversation_audit(audit)
            serialized = json.dumps(
                audit,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            if not audit.get("conversation_found"):
                failures.append("audit conversation not found")
            for value in assertion.get("forbidden", []):
                if value in serialized or value in rendered:
                    failures.append(
                        f"audit unexpectedly exposes {value!r}"
                    )
            for section in assertion.get("non_empty", []):
                value = audit.get(section)
                if not value:
                    failures.append(f"audit section {section!r} is empty")
            return failures

        if kind == "audit_preference_update_count":
            audit = build_conversation_audit(session, conversation)
            count = len(audit.get("preference_updates", []))
            if count < assertion["min"]:
                failures.append(
                    f"audit preference updates: expected at least "
                    f"{assertion['min']}, got {count}"
                )
            return failures

    failures.append(f"unsupported assertion type {kind!r}")
    return failures


def evaluate_cases(
    cases: Sequence[Week5Case],
    *,
    engine: Any | None = None,
    cases_path: str | Path = CASES_PATH,
) -> Week5Evaluation:
    """Execute cases in rolled-back PostgreSQL transactions."""
    if engine is None:
        from app.db.engine import engine as default_engine

        engine = default_engine
    results: list[Week5CaseResult] = []
    for case in cases:
        failures: list[str] = []
        connection = engine.connect()
        transaction = connection.begin()
        try:
            factory = sessionmaker(
                bind=connection,
                join_transaction_mode="create_savepoint",
                expire_on_commit=False,
            )
            replacements = _property_placeholders(factory)
            state = _CaseState(factory)
            steps = _substitute_placeholders(case.steps, replacements)
            assertions = _substitute_placeholders(case.assertions, replacements)
            for step in steps:
                _execute_step(step, state)
            for assertion in assertions:
                failures.extend(_check_assertion(assertion, state))
        except Exception as exc:  # pragma: no cover - safety reporting path
            failures.append(f"execution error: {type(exc).__name__}: {exc}")
        finally:
            transaction.rollback()
            connection.close()
        results.append(
            Week5CaseResult(
                case=case,
                passed=not failures,
                failures=tuple(failures),
            )
        )
    passed = sum(1 for result in results if result.passed)
    return Week5Evaluation(
        cases_total=len(results),
        passed=passed,
        failed=len(results) - passed,
        results=tuple(results),
    )


def render_report(evaluation: Week5Evaluation) -> str:
    lines = [
        "# Week 5 deterministic workflow evaluation",
        "",
        f"- Cases: {evaluation.cases_total}",
        f"- Passed: {evaluation.passed}",
        f"- Failed: {evaluation.failed}",
        "",
    ]
    for result in evaluation.results:
        status = "PASS" if result.passed else "FAIL"
        lines.append(
            f"- {status} {result.case.id} [{result.case.category}] "
            f"{result.case.description}"
        )
        for failure in result.failures:
            lines.append(f"  - {failure}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic Week 5 workflow evaluation cases."
    )
    parser.add_argument("--cases", default=str(CASES_PATH))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    cases = load_cases(args.cases)
    evaluation = evaluate_cases(cases, cases_path=args.cases)
    if args.json:
        print(
            json.dumps(
                {
                    "cases_total": evaluation.cases_total,
                    "passed": evaluation.passed,
                    "failed": evaluation.failed,
                    "results": [
                        {
                            "id": result.case.id,
                            "category": result.case.category,
                            "passed": result.passed,
                            "failures": list(result.failures),
                        }
                        for result in evaluation.results
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        print(render_report(evaluation))
    return 0 if evaluation.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
