"""Deterministic fake LLM client for tests."""

from collections import deque
from collections.abc import Iterable

from app.llm.client import LLMError, LLMProviderError, LLMRequest, LLMResponse

FakeOutcome = LLMResponse | LLMError


class FakeLLMClient:
    """Return predefined outcomes in order without making network requests."""

    def __init__(self, outcomes: Iterable[FakeOutcome]) -> None:
        self._outcomes = deque(outcomes)
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Record the request and return or raise the next configured outcome."""
        self.requests.append(request)

        if not self._outcomes:
            raise LLMProviderError("FakeLLMClient has no remaining outcomes")

        outcome = self._outcomes.popleft()
        if isinstance(outcome, LLMError):
            raise outcome
        return outcome
