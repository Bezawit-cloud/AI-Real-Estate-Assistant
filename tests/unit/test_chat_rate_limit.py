"""Unit tests for the in-process chat rate limiter."""

from __future__ import annotations

from app.api.chat import SlidingWindowRateLimiter


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_requests_over_limit_return_retry_after_until_window_advances():
    clock = _Clock()
    limiter = SlidingWindowRateLimiter(clock=clock)

    assert limiter.check("127.0.0.1", limit=2, window_seconds=60.0) is None
    clock.now = 110.0
    assert limiter.check("127.0.0.1", limit=2, window_seconds=60.0) is None
    assert limiter.check("127.0.0.1", limit=2, window_seconds=60.0) == 50

    clock.now = 160.0
    assert limiter.check("127.0.0.1", limit=2, window_seconds=60.0) is None


def test_rate_limits_are_isolated_per_key():
    clock = _Clock()
    limiter = SlidingWindowRateLimiter(clock=clock)

    assert limiter.check("client-a", limit=1) is None
    assert limiter.check("client-a", limit=1) == 60
    assert limiter.check("client-b", limit=1) is None


def test_reset_clears_existing_rate_limit_state():
    clock = _Clock()
    limiter = SlidingWindowRateLimiter(clock=clock)
    assert limiter.check("127.0.0.1", limit=1) is None
    assert limiter.check("127.0.0.1", limit=1) == 60

    limiter.reset()

    assert limiter.check("127.0.0.1", limit=1) is None
