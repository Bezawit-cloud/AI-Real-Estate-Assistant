"""Deterministic emotional-tone cues and brief natural acknowledgements.

The model still writes the conversation, but obvious emotional context is
detected in Python so it can be surfaced in trusted prompt state and a brief
acknowledgement can be guaranteed without changing property facts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMOTION_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "frustration",
        "I understand this has been frustrating.",
        re.compile(
            r"\b(?:frustrat(?:ed|ing|ion)|annoyed|angry|furious|"
            r"fed\s+up|sick\s+of|tired\s+of|had\s+enough|"
            r"losing\s+patience|ridiculous|waste\s+of\s+time|"
            r"terrible\s+service|bad\s+experience|scam(?:med)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "stress",
        "I can see this feels stressful.",
        re.compile(
            r"\b(?:stressed(?:\s+out)?|overwhelmed|anxious|worried|"
            r"nervous|panicking|under\s+pressure|desperate|scared|"
            r"afraid|can't\s+sleep|cannot\s+sleep)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disappointment",
        "I'm sorry this has been disappointing.",
        re.compile(
            r"\b(?:disappointed|disappointing|sad|upset|discouraged|"
            r"heartbroken|let\s+down|unhappy)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "urgency",
        "I understand timing matters here.",
        re.compile(
            r"\b(?:urgent(?:ly)?|asap|as\s+soon\s+as\s+possible|"
            r"in\s+a\s+hurry|running\s+out\s+of\s+time|deadline|"
            r"emergency|need\s+it\s+now|moving\s+soon|right\s+away)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "confusion",
        "I understand this feels confusing.",
        re.compile(
            r"\b(?:confused|confusing|don't\s+understand|"
            r"do\s+not\s+understand|not\s+sure\s+what\s+to\s+do|"
            r"lost\s+track|unclear)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "excitement",
        "That sounds exciting.",
        re.compile(
            r"\b(?:excited|thrilled|delighted|can't\s+wait|"
            r"cannot\s+wait|looking\s+forward|great\s+news)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "celebration",
        "Congratulations!",
        re.compile(
            r"\b(?:got\s+married|getting\s+married|wedding|engaged|"
            r"newlyweds?|new\s+baby|graduated)\b",
            re.IGNORECASE,
        ),
    ),
)

_ALREADY_ACKNOWLEDGED_PATTERN = re.compile(
    r"\b(?:i'm\s+sorry|i\s+am\s+sorry|sorry\s+to\s+hear|apologi[sz]e|"
    r"i\s+understand|i\s+can\s+see|i\s+hear\s+you|i\s+get\s+it|"
    r"that\s+sounds|that\s+must|no\s+wonder|take\s+your\s+time|"
    r"congratulations|glad\s+to\s+hear|of\s+course|certainly|"
    r"frustrat|stress|overwhelm|disappoint|exciting)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EmotionalContext:
    """A detected emotional cue and a short plain acknowledgement."""

    category: str
    acknowledgement: str

    def prompt_note(self) -> str:
        return (
            f"Customer tone cue: {self.category}. Acknowledge it briefly and "
            "naturally in one short sentence, then guide back to the property "
            "need without over-apologizing, gushing, making assumptions, or "
            "small talk."
        )


def detect_emotional_context(text: str) -> EmotionalContext | None:
    """Detect obvious emotional context in one customer message."""
    normalized = " ".join(text.split())
    if not normalized:
        return None
    for category, acknowledgement, pattern in _EMOTION_PATTERNS:
        if pattern.search(normalized):
            return EmotionalContext(
                category=category,
                acknowledgement=acknowledgement,
            )
    return None


def ensure_emotional_acknowledgement(
    reply: str,
    context: EmotionalContext | None,
) -> str:
    """Prepend a brief acknowledgement when the reply has none yet.

    The property content of the model reply is preserved verbatim and remains
    subject to the normal grounding check afterwards.
    """
    if context is None:
        return reply
    stripped = reply.strip()
    if not stripped:
        return context.acknowledgement
    if _ALREADY_ACKNOWLEDGED_PATTERN.search(stripped):
        return reply
    return f"{context.acknowledgement} {stripped}"


__all__ = [
    "EmotionalContext",
    "detect_emotional_context",
    "ensure_emotional_acknowledgement",
]
