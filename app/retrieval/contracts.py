"""Shared retrieval outcome values.

The API, agent tools, and evaluator all use these statuses so a genuine
no-match, insufficient listing evidence, and a retrieval error cannot be
confused with each other.
"""

from __future__ import annotations

from typing import Literal

MatchStatus = Literal["match", "no_match", "insufficient_evidence", "error"]

MATCH: MatchStatus = "match"
NO_MATCH: MatchStatus = "no_match"
INSUFFICIENT_EVIDENCE: MatchStatus = "insufficient_evidence"
ERROR: MatchStatus = "error"

MATCH_STATUSES: tuple[MatchStatus, ...] = (
    MATCH,
    NO_MATCH,
    INSUFFICIENT_EVIDENCE,
    ERROR,
)


class RetrievalError(RuntimeError):
    """A retrieval provider/index could not produce a result.

    Retrieval errors are deliberately distinct from no-match outcomes.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
