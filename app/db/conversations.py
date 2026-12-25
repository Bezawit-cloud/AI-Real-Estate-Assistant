"""Persistence helpers for operational conversations, messages, and turn traces.

Complete message history is retained verbatim for continuity under the
retention policy in ``app/privacy.py``. Structured CRM contact records live in
the action tables and require valid conversation-scoped consent.
"""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Conversation, ConversationMessage, TurnTrace
from app.llm.client import (
    LLMMessage,
    LLMToolCallMessage,
    LLMToolResultMessage,
)
from app.util.redaction import redact_text, redact_tool_arguments


def _payload_for(
    message: LLMMessage | LLMToolCallMessage | LLMToolResultMessage,
) -> dict:
    payload = message.model_dump(mode="json")
    if isinstance(message, LLMToolCallMessage):
        for call in payload.get("tool_calls", []):
            arguments = call.get("arguments", {})
            if isinstance(arguments, dict):
                call["arguments"] = redact_tool_arguments(arguments)
    return payload


def ensure_conversation(session: Session, conversation_id: str) -> Conversation:
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        conversation = Conversation(id=conversation_id)
        session.add(conversation)
        session.flush()
    return conversation


def load_messages(
    session: Session,
    conversation_id: str,
) -> list[LLMMessage | LLMToolCallMessage | LLMToolResultMessage]:
    rows = session.scalars(
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation_id)
        .order_by(ConversationMessage.id)
    ).all()

    messages: list[LLMMessage | LLMToolCallMessage | LLMToolResultMessage] = []
    for row in rows:
        if row.message_type in ("user", "assistant"):
            messages.append(LLMMessage.model_validate(row.payload))
        elif row.message_type == "tool_call":
            messages.append(LLMToolCallMessage.model_validate(row.payload))
        elif row.message_type == "tool_result":
            messages.append(LLMToolResultMessage.model_validate(row.payload))
        else:
            raise ValueError(f"Unknown message type: {row.message_type}")
    return messages


def append_message(
    session: Session,
    conversation_id: str,
    message: LLMMessage | LLMToolCallMessage | LLMToolResultMessage,
) -> ConversationMessage:
    conversation = ensure_conversation(session, conversation_id)
    conversation.updated_at = func.now()

    if isinstance(message, LLMMessage):
        message_type = message.role
    elif isinstance(message, LLMToolCallMessage):
        message_type = "tool_call"
    elif isinstance(message, LLMToolResultMessage):
        message_type = "tool_result"
    else:
        raise ValueError(f"Unsupported message type: {type(message).__name__}")

    row = ConversationMessage(
        conversation_id=conversation_id,
        message_type=message_type,
        payload=_payload_for(message),
    )
    session.add(row)
    session.flush()
    return row


def create_turn_trace(
    session: Session,
    *,
    conversation_id: str,
    user_message: str,
) -> TurnTrace:
    ensure_conversation(session, conversation_id)
    trace = TurnTrace(
        trace_id=uuid4().hex,
        conversation_id=conversation_id,
        user_message=redact_text(user_message) or user_message,
        outcome="running",
    )
    session.add(trace)
    session.flush()
    return trace


def finish_turn_trace(
    session: Session,
    trace_id: str,
    *,
    assistant_response: Optional[str],
    model: Optional[str],
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    latency_ms: int,
    outcome: str,
    tool_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    errors: list[dict[str, Any]],
) -> TurnTrace | None:
    trace = session.scalar(
        select(TurnTrace).where(TurnTrace.trace_id == trace_id)
    )
    if trace is None:
        return None

    trace.assistant_response = redact_text(assistant_response)
    trace.model = model
    trace.input_tokens = input_tokens
    trace.output_tokens = output_tokens
    trace.latency_ms = latency_ms
    trace.outcome = outcome
    trace.tool_calls = tool_calls or None
    trace.tool_results = tool_results or None
    trace.errors = errors or None
    session.flush()
    return trace
