"""Conversation context windowing and conservative token budgeting.

The full conversation remains in PostgreSQL; this module only selects the
bounded history sent to the model for one request. No provider-specific
tokenizer is available in the current dependency set, so token counts are a
conservative character-based estimate. The estimate is intentionally an
approximation and is not a guarantee of a provider's exact token count.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from app.llm.client import (
    LLMHistoryMessage,
    LLMMessage,
    LLMToolCallMessage,
    LLMToolResultMessage,
    ToolDefinition,
)

DEFAULT_MAX_HISTORY_MESSAGES = 20
DEFAULT_MAX_CONTEXT_TOKENS = 12000
DEFAULT_CHARS_PER_TOKEN = 3
DEFAULT_MESSAGE_OVERHEAD_TOKENS = 4

MAX_HISTORY_MESSAGES_ENV = "LLM_CONTEXT_MAX_MESSAGES"
MAX_CONTEXT_TOKENS_ENV = "LLM_CONTEXT_TOKEN_BUDGET"


class ContextBudgetExceeded(Exception):
    """The required system prompt and current message cannot fit the budget."""


@dataclass(frozen=True)
class ConversationContextLimits:
    """Configurable limits for model-visible conversation context.

    ``max_history_messages`` applies to prior conversation messages only.
    The current user message and current-turn tool messages are always kept
    when they fit within ``max_context_tokens``.
    """

    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS

    def __post_init__(self) -> None:
        if self.max_history_messages < 0:
            raise ValueError("max_history_messages must be at least 0")
        if self.max_context_tokens < 1:
            raise ValueError("max_context_tokens must be at least 1")

    @classmethod
    def from_env(cls) -> "ConversationContextLimits":
        """Load limits from environment variables with safe defaults."""
        return cls(
            max_history_messages=_read_int_env(
                MAX_HISTORY_MESSAGES_ENV,
                DEFAULT_MAX_HISTORY_MESSAGES,
                minimum=0,
            ),
            max_context_tokens=_read_int_env(
                MAX_CONTEXT_TOKENS_ENV,
                DEFAULT_MAX_CONTEXT_TOKENS,
                minimum=1,
            ),
        )


@dataclass(frozen=True)
class ContextWindow:
    """Model-ready message context and metadata about what was excluded."""

    messages: tuple[LLMHistoryMessage, ...]
    estimated_tokens: int
    dropped_messages: int
    max_history_messages: int
    max_context_tokens: int
    summary: str | None = None
    effective_system_prompt: str | None = None

    @property
    def history_message_count(self) -> int:
        return len(self.messages)


SummaryBuilder = Callable[[Sequence[LLMHistoryMessage]], str | None]
_SUMMARY_SEPARATOR = "\n\n"


def _read_int_env(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    if value < minimum:
        return default
    return value


def estimate_text_tokens(text: str) -> int:
    """Conservatively estimate tokens using a character-count heuristic."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / DEFAULT_CHARS_PER_TOKEN))


def _estimate_json_tokens(value: Any) -> int:
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return estimate_text_tokens(serialized)


def estimate_message_tokens(message: LLMHistoryMessage) -> int:
    """Estimate tokens for one provider-neutral history message."""
    if isinstance(message, LLMMessage):
        return DEFAULT_MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(
            message.content
        )
    if isinstance(message, LLMToolCallMessage):
        payload = [call.model_dump(mode="json") for call in message.tool_calls]
        return DEFAULT_MESSAGE_OVERHEAD_TOKENS + _estimate_json_tokens(payload)
    if isinstance(message, LLMToolResultMessage):
        payload = [
            result.model_dump(mode="json") for result in message.tool_results
        ]
        return DEFAULT_MESSAGE_OVERHEAD_TOKENS + _estimate_json_tokens(payload)
    raise TypeError(f"Unsupported history message type: {type(message).__name__}")


def estimate_history_tokens(messages: Sequence[LLMHistoryMessage]) -> int:
    return sum(estimate_message_tokens(message) for message in messages)


def estimate_request_tokens(
    *,
    system_prompt: str,
    tools: Sequence[ToolDefinition] = (),
    history: Sequence[LLMHistoryMessage] = (),
) -> int:
    """Estimate all model-visible context for a request.

    The system instruction, tool definitions, prior history, and current-turn
    messages are counted together so trimming respects one total budget.
    """
    total = DEFAULT_MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(system_prompt)
    if tools:
        total += _estimate_json_tokens(
            [tool.model_dump(mode="json") for tool in tools]
        )
    total += estimate_history_tokens(history)
    return total


def _tool_pair_matches(
    call_message: LLMToolCallMessage,
    result_message: LLMToolResultMessage,
) -> bool:
    call_ids = {call.id for call in call_message.tool_calls if call.id}
    result_ids = {
        result.call_id for result in result_message.tool_results if result.call_id
    }
    if call_ids and result_ids:
        return call_ids <= result_ids
    return True


def _sanitize_prior_history(
    messages: Sequence[LLMHistoryMessage],
) -> list[LLMHistoryMessage]:
    """Drop orphan tool messages and leading non-user messages from history.

    Persisted history should already be well formed. This defensive pass keeps
    provider history valid even if a malformed row exists and ensures a trimmed
    request does not start with an assistant or tool message.
    """
    sanitized: list[LLMHistoryMessage] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if isinstance(message, LLMToolCallMessage):
            next_index = index + 1
            if (
                next_index < len(messages)
                and isinstance(messages[next_index], LLMToolResultMessage)
                and _tool_pair_matches(message, messages[next_index])
            ):
                sanitized.extend((message, messages[next_index]))
                index += 2
                continue
            index += 1
            continue
        if isinstance(message, LLMToolResultMessage):
            # An orphan result is not valid provider history.
            index += 1
            continue
        sanitized.append(message)
        index += 1

    while sanitized and not (
        isinstance(sanitized[0], LLMMessage) and sanitized[0].role == "user"
    ):
        sanitized.pop(0)
    return sanitized


def _group_into_turns(
    messages: Sequence[LLMHistoryMessage],
) -> list[list[LLMHistoryMessage]]:
    turns: list[list[LLMHistoryMessage]] = []
    current: list[LLMHistoryMessage] | None = None
    for message in messages:
        if isinstance(message, LLMMessage) and message.role == "user":
            if current is not None:
                turns.append(current)
            current = [message]
        elif current is not None:
            current.append(message)
    if current is not None:
        turns.append(current)
    return turns


def _safe_summary(
    summary_builder: SummaryBuilder | None,
    dropped: Sequence[LLMHistoryMessage],
) -> str | None:
    if summary_builder is None or not dropped:
        return None
    try:
        summary = summary_builder(dropped)
    except Exception:
        return None
    if not isinstance(summary, str):
        return None
    cleaned = summary.strip()
    return cleaned or None


def _compose_system_prompt(
    system_prompt: str,
    summary: str | None,
) -> str:
    if not summary:
        return system_prompt
    return f"{system_prompt}{_SUMMARY_SEPARATOR}{summary}"


def build_context_window(
    messages: Sequence[LLMHistoryMessage],
    *,
    system_prompt: str,
    tools: Sequence[ToolDefinition] = (),
    limits: ConversationContextLimits | None = None,
    summary_builder: SummaryBuilder | None = None,
) -> ContextWindow:
    """Return a bounded model context from full conversation messages.

    ``messages`` contains prior persisted history followed by the current
    user message and any current-turn assistant/tool messages. Prior history is
    selected as a contiguous suffix of complete conversation turns, preserving
    tool-call/tool-result pairs. Older history outside that window is passed to
    ``summary_builder`` (when supplied) and the rendered summary is included in
    the effective system prompt without replacing recent messages. The current
    user message is required and is preserved verbatim. If the required system
    prompt, tools, and current turn exceed the token budget,
    ``ContextBudgetExceeded`` is raised for a deterministic runtime fallback.
    """
    if limits is None:
        limits = ConversationContextLimits.from_env()

    current_user_index: int | None = None
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, LLMMessage) and message.role == "user":
            current_user_index = index
            break
    if current_user_index is None:
        raise ValueError("messages must include a current user message")

    prior = list(messages[:current_user_index])
    current_turn = list(messages[current_user_index:])
    sanitized_prior = _sanitize_prior_history(prior)
    turns = _group_into_turns(sanitized_prior)

    base_tokens = estimate_request_tokens(
        system_prompt=system_prompt,
        tools=tools,
        history=current_turn,
    )
    if base_tokens > limits.max_context_tokens:
        raise ContextBudgetExceeded(
            "System instructions, tools, and the current message exceed the "
            "configured context token budget."
        )

    selected_turns: list[list[LLMHistoryMessage]] = []
    selected_message_count = 0
    estimated_tokens = base_tokens

    for turn in reversed(turns):
        if selected_message_count + len(turn) > limits.max_history_messages:
            break
        turn_tokens = estimate_history_tokens(turn)
        if estimated_tokens + turn_tokens > limits.max_context_tokens:
            break
        selected_turns.append(turn)
        selected_message_count += len(turn)
        estimated_tokens += turn_tokens

    selected = list(reversed(selected_turns))
    selected_history = [
        message for turn in selected for message in turn
    ]
    final_messages = [*selected_history, *current_turn]
    dropped = turns[: len(turns) - len(selected)]
    dropped_messages_flat = [
        message for turn in dropped for message in turn
    ]
    summary = _safe_summary(summary_builder, dropped_messages_flat)
    effective_prompt = _compose_system_prompt(system_prompt, summary)
    final_estimated_tokens = estimate_request_tokens(
        system_prompt=effective_prompt,
        tools=tools,
        history=final_messages,
    )
    if (
        summary is not None
        and final_estimated_tokens > limits.max_context_tokens
    ):
        # Recent messages are preserved in full. If the summary does not fit in
        # the remaining budget, omit it rather than dropping recent context.
        summary = None
        effective_prompt = system_prompt
        final_estimated_tokens = estimate_request_tokens(
            system_prompt=effective_prompt,
            tools=tools,
            history=final_messages,
        )
    return ContextWindow(
        messages=tuple(final_messages),
        estimated_tokens=final_estimated_tokens,
        dropped_messages=max(0, len(prior) - len(selected_history)),
        max_history_messages=limits.max_history_messages,
        max_context_tokens=limits.max_context_tokens,
        summary=summary,
        effective_system_prompt=effective_prompt,
    )
