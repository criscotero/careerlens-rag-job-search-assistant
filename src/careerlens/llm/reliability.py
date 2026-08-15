"""Retry, backoff, and budget enforcement for model calls.

Model APIs are unreliable external dependencies and are treated as such:

* every call has a timeout;
* retries are bounded, jittered, and only attempted for errors that could
  plausibly succeed on a second try;
* a request-scoped budget caps total tokens, spend and model calls so that a
  runaway loop is impossible even if every individual limit is respected.

Deliberately not implemented: a circuit breaker. With a single provider and a
single process, the bounded retry already caps the blast radius of an outage,
and an untested breaker is worse than none. The seam to add one is
`RetryPolicy.should_retry`.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Any

from careerlens.exceptions import (
    BudgetExceededError,
    CareerLensError,
    LLMError,
    LLMTimeoutError,
)
from careerlens.observability import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded exponential backoff with full jitter."""

    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    #: Multiplier per attempt.
    factor: float = 2.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    def should_retry(self, error: BaseException, attempt: int) -> bool:
        """Whether `attempt` (1-based) may be followed by another try."""
        if attempt >= self.max_attempts:
            return False
        if isinstance(error, CareerLensError):
            return error.retryable
        # asyncio.TimeoutError from wait_for, before it is translated.
        return isinstance(error, TimeoutError)

    def delay_for(self, attempt: int) -> float:
        """Full-jitter backoff.

        Full jitter (uniform over [0, capped]) rather than exponential-plus-
        noise: with several concurrent requests hitting the same rate limit,
        deterministic backoff makes them retry in lockstep and re-trip it.
        """
        capped = min(
            self.max_delay_s, self.base_delay_s * (self.factor ** (attempt - 1))
        )
        # Not security-sensitive; the stdlib generator is the right tool.
        return random.uniform(0.0, capped)  # noqa: S311


@dataclass(slots=True)
class RequestBudget:
    """Per-request ceiling on model usage.

    One of these is created at the start of a use case and threaded through
    every model call it makes. It is what makes "the agent cannot spend more
    than $0.10 answering one question" a checked invariant rather than a hope.
    """

    max_tokens: int = 60_000
    max_cost_usd: float = 0.10
    max_calls: int = 12

    tokens_used: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def check(self) -> None:
        """Raise if the budget is already exhausted. Called before each spend."""
        if self.calls >= self.max_calls:
            raise BudgetExceededError(
                "Model call budget exhausted for this request",
                limit_type="calls",
                limit=self.max_calls,
                used=self.calls,
            )
        if self.tokens_used >= self.max_tokens:
            raise BudgetExceededError(
                "Token budget exhausted for this request",
                limit_type="tokens",
                limit=self.max_tokens,
                used=self.tokens_used,
            )
        if self.cost_usd >= self.max_cost_usd:
            raise BudgetExceededError(
                "Cost budget exhausted for this request",
                limit_type="cost_usd",
                limit=self.max_cost_usd,
                used=round(self.cost_usd, 6),
            )

    def charge(self, *, tokens: int, cost_usd: float) -> None:
        """Record a completed call. Never raises: the spend already happened."""
        self.calls += 1
        self.tokens_used += max(0, tokens)
        self.cost_usd += max(0.0, cost_usd)

    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.tokens_used)

    def snapshot(self) -> dict[str, Any]:
        return {
            "budget_calls": self.calls,
            "budget_tokens": self.tokens_used,
            "budget_cost_usd": round(self.cost_usd, 6),
        }


@dataclass(slots=True)
class ConcurrencyLimiter:
    """Caps concurrent provider calls.

    Without this, a burst of API requests turns into the same burst against the
    provider, which converts a latency problem into a rate-limit problem. The
    semaphore is created lazily so the limiter can be constructed outside a
    running event loop.
    """

    limit: int = 8
    _semaphore: asyncio.Semaphore | None = field(default=None, init=False, repr=False)

    def _get(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.limit)
        return self._semaphore

    async def __aenter__(self) -> None:
        await self._get().acquire()

    async def __aexit__(self, *exc: object) -> None:
        self._get().release()


async def call_with_retries(
    operation: Any,
    *,
    policy: RetryPolicy,
    timeout_s: float,
    on_retry: Any = None,
) -> Any:
    """Run `operation()` with a timeout and bounded retries.

    `operation` is an async zero-argument callable, re-invoked from scratch on
    each attempt so that nothing from a failed attempt leaks into the next one.
    Returns `(result, attempts, last_retry_reason)`.
    """
    last_error: BaseException | None = None
    reason = ""

    for attempt in range(1, policy.max_attempts + 1):
        try:
            result = await asyncio.wait_for(operation(), timeout=timeout_s)
        except TimeoutError as exc:
            last_error = LLMTimeoutError(
                "Model call exceeded its timeout",
                timeout_s=timeout_s,
                attempt=attempt,
            )
            last_error.__cause__ = exc
        except LLMError as exc:
            last_error = exc
        else:
            return result, attempt, reason

        reason = type(last_error).__name__
        if not policy.should_retry(last_error, attempt):
            break

        delay = policy.delay_for(attempt)
        log.warning(
            "llm.retry",
            attempt=attempt,
            max_attempts=policy.max_attempts,
            delay_s=round(delay, 3),
            reason=reason,
        )
        if on_retry is not None:
            on_retry(attempt, reason)
        await asyncio.sleep(delay)

    assert last_error is not None
    raise last_error
