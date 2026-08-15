"""When to run an agent at all, and the limits it runs under.

The routing decision first, because it is the more consequential one.

An agent is justified when the number and order of steps genuinely depends on
what earlier steps return. In this system that is true of exactly one request
shape: "find me a role and write the cover letter", where the letter's input is
the search's output and the model has to choose which result to write about.

Everything else -- a plain job search, a general career question -- has a fixed
shape: understand the query, retrieve, generate, verify. Running that through an
agent would add a planning round trip, a tool-call round trip, and the
possibility of the model deciding not to search at all, in exchange for nothing.
`select_strategy` therefore routes it to a deterministic workflow.

That routing is itself deterministic: it reads a structured `SearchIntent`, not a
model's opinion about which path to take. See docs/decisions/0006.

The limits second. `AgentLimits` are all enforced in `workflows/agent_loop.py`,
and hitting any of them terminates the loop with whatever it has. There is no
configuration in which this agent can loop indefinitely.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum

from careerlens.config import AgentSettings
from careerlens.exceptions import AgentLimitExceededError
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.schemas.search import SearchIntent


class Strategy(StrEnum):
    """How to serve one turn."""

    #: Fixed pipeline: retrieve, generate, verify. The default.
    WORKFLOW = "workflow"
    #: Bounded tool-calling loop. Only for genuinely multi-step requests.
    AGENT = "agent"
    #: No retrieval: general career conversation.
    CHAT = "chat"


def select_strategy(
    intent: SearchIntent,
    *,
    agent_enabled: bool = True,
    has_profile: bool = True,
) -> Strategy:
    """Choose the execution strategy from a structured intent.

    Pure and deterministic, so the same message always takes the same path and
    the choice is unit-testable.
    """
    if not intent.is_job_search and not intent.wants_cover_letter:
        return Strategy.CHAT

    # A cover letter needs a posting to write about and a profile to write from.
    # Without a profile there is nothing to ground the letter in, so the request
    # degrades to a search rather than producing a letter about nobody.
    if intent.wants_cover_letter and agent_enabled and has_profile:
        return Strategy.AGENT

    return Strategy.WORKFLOW


@dataclass(frozen=True, slots=True)
class AgentLimits:
    """Every ceiling the loop enforces."""

    max_iterations: int = 4
    max_wall_clock_s: float = 45.0
    max_tool_calls: int = 6
    allowed_tools: tuple[str, ...] = ()

    @classmethod
    def from_settings(cls, settings: AgentSettings) -> AgentLimits:
        return cls(
            max_iterations=settings.max_iterations,
            max_wall_clock_s=settings.max_wall_clock_s,
            max_tool_calls=settings.max_tool_calls,
            allowed_tools=tuple(settings.allowed_tools),
        )


class TerminationReason(StrEnum):
    """Why the loop stopped. Recorded on every run."""

    ANSWERED = "answered"
    MAX_ITERATIONS = "max_iterations"
    TIMEOUT = "timeout"
    MAX_TOOL_CALLS = "max_tool_calls"
    BUDGET_EXCEEDED = "budget_exceeded"
    ERROR = "error"


@dataclass(slots=True)
class LoopGuard:
    """Tracks a running loop against its limits.

    Separated from the loop so the limit arithmetic can be tested on its own,
    and so that "did we stop for the right reason?" is answerable without
    running a model.
    """

    limits: AgentLimits
    budget: RequestBudget
    iterations: int = 0
    tool_calls: int = 0
    started_at: float = 0.0

    def __post_init__(self) -> None:
        if self.started_at == 0.0:
            self.started_at = time.monotonic()

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    def check(self) -> TerminationReason | None:
        """The reason to stop, or None to continue."""
        if self.iterations >= self.limits.max_iterations:
            return TerminationReason.MAX_ITERATIONS
        if self.elapsed_s >= self.limits.max_wall_clock_s:
            return TerminationReason.TIMEOUT
        if self.tool_calls >= self.limits.max_tool_calls:
            return TerminationReason.MAX_TOOL_CALLS
        try:
            self.budget.check()
        except Exception:
            return TerminationReason.BUDGET_EXCEEDED
        return None

    def require_capacity(self) -> None:
        """Raise if the loop cannot proceed. Used before the first iteration."""
        reason = self.check()
        if reason is not None:
            raise AgentLimitExceededError(
                "Agent cannot proceed",
                reason=str(reason),
                iterations=self.iterations,
                tool_calls=self.tool_calls,
                elapsed_s=round(self.elapsed_s, 2),
            )

    def record_iteration(self) -> None:
        self.iterations += 1

    def record_tool_call(self) -> None:
        self.tool_calls += 1

    def remaining_time_s(self) -> float:
        return max(0.0, self.limits.max_wall_clock_s - self.elapsed_s)

    def snapshot(self) -> dict[str, float | int]:
        return {
            "iterations": self.iterations,
            "tool_calls": self.tool_calls,
            "elapsed_s": round(self.elapsed_s, 2),
            **self.budget.snapshot(),
        }
