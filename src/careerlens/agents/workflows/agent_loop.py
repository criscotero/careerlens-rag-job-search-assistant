"""The bounded tool-calling loop.

    plan (model) -> tool selection -> validate args -> execute -> observe
         ^                                                          |
         +----------------------------------------------------------+
                        (bounded: iterations, time, calls, budget)

Written directly rather than delegated to a framework's agent executor. The loop
is about 120 lines, and owning it is what makes every guarantee in
`policies.py` real: the previous implementation used `AgentExecutor` with no
`max_iterations` set, which meant the only thing bounding a runaway loop was the
model deciding to stop.

Guarantees this implementation provides:

* it terminates -- every path through the loop either produces an answer or hits
  a checked limit;
* a tool the model names that is not in the allowlist is refused, and the
  refusal is fed back so the model can recover instead of failing the turn;
* invalid tool arguments produce a specific, actionable error message rather
  than an exception;
* a tool that fails is reported to the model, which can then tell the user
  honestly rather than inventing a result;
* conversation state grows by bounded increments -- tool results are truncated
  before being appended.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from careerlens.agents.policies import AgentLimits, LoopGuard, TerminationReason
from careerlens.agents.tools.base import ToolContext, ToolRegistry
from careerlens.exceptions import (
    BudgetExceededError,
    LLMError,
    ToolExecutionError,
    ToolInputError,
)
from careerlens.llm.client import LLMRequest, LLMResponse, Message, ToolCall
from careerlens.llm.reliability import RequestBudget
from careerlens.observability import get_logger, record_agent_iteration, span

log = get_logger(__name__)

#: Characters of a tool result appended to the transcript. A search returning
#: eight postings can be several thousand characters, and appending all of it on
#: every iteration is how an agent's context grows quadratically.
MAX_TOOL_RESULT_CHARS = 6_000


@dataclass(slots=True)
class AgentTrace:
    """What the loop did. Returned alongside the answer, logged, and asserted on."""

    iterations: int = 0
    #: One entry per tool call, in order: the tool's name, whether it succeeded,
    #: the postings its arguments named, and whether those postings had already
    #: been surfaced by an earlier call in the same turn. That last flag is what
    #: makes "search, then draft about what search returned" a checkable claim
    #: rather than a sentence in a dataset's notes field.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    termination: TerminationReason = TerminationReason.ANSWERED
    elapsed_s: float = 0.0
    tokens_used: int = 0
    cost_usd: float = 0.0

    def as_log_fields(self) -> dict[str, Any]:
        return {
            "agent_iterations": self.iterations,
            "agent_tool_calls": [c["tool"] for c in self.tool_calls],
            "agent_termination": str(self.termination),
            "agent_elapsed_s": round(self.elapsed_s, 2),
            "agent_tokens": self.tokens_used,
            "agent_cost_usd": round(self.cost_usd, 6),
        }


@dataclass(slots=True)
class AgentOutcome:
    """The loop's result."""

    text: str
    trace: AgentTrace
    messages: list[Message]
    #: Job ids surfaced by tools during the run, for citation verification.
    visible_job_ids: frozenset[str] = frozenset()
    #: Postings surfaced by tools, keyed by job_id. Carries enough to render
    #: the evidence block for the synthesis step that turns the loop's prose
    #: into a verifiable structured answer.
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)


class AgentLoop:
    """Runs a model with tools until it answers or hits a limit."""

    def __init__(
        self,
        *,
        client: Any,
        registry: ToolRegistry,
        limits: AgentLimits,
        role: str = "answer",
    ) -> None:
        self._client = client
        self._registry = registry
        self._limits = limits
        self._role = role

    async def run(
        self,
        *,
        messages: list[Message],
        tool_context: ToolContext,
        budget: RequestBudget,
        prompt_name: str | None = None,
        prompt_version: str | None = None,
    ) -> AgentOutcome:
        guard = LoopGuard(limits=self._limits, budget=budget)
        transcript = list(messages)
        trace = AgentTrace()
        visible: set[str] = set(tool_context.visible_job_ids)
        evidence: dict[str, dict[str, Any]] = {}
        answer = ""

        with span("agent.loop", max_iterations=self._limits.max_iterations):
            while True:
                stop = guard.check()
                if stop is not None:
                    trace.termination = stop
                    log.warning(
                        "agent.limit_reached", reason=str(stop), **guard.snapshot()
                    )
                    break

                guard.record_iteration()
                trace.iterations = guard.iterations

                try:
                    response = await self._step(
                        transcript,
                        budget=budget,
                        guard=guard,
                        prompt_name=prompt_name,
                        prompt_version=prompt_version,
                    )
                except BudgetExceededError:
                    trace.termination = TerminationReason.BUDGET_EXCEEDED
                    break
                except LLMError as exc:
                    log.warning("agent.model_error", error_code=exc.error_code)
                    trace.termination = TerminationReason.ERROR
                    break

                trace.tokens_used += response.usage.total_tokens
                trace.cost_usd += response.cost_usd

                if not response.tool_calls:
                    answer = response.text
                    trace.termination = TerminationReason.ANSWERED
                    break

                transcript.append(
                    Message.assistant(
                        content=response.text, tool_calls=response.tool_calls
                    )
                )

                for call in response.tool_calls:
                    if guard.tool_calls >= self._limits.max_tool_calls:
                        transcript.append(
                            Message.tool_result(
                                tool_call_id=call.id,
                                name=call.name,
                                content=(
                                    "Tool call budget for this request is "
                                    "exhausted. Answer with what you have."
                                ),
                            )
                        )
                        continue

                    guard.record_tool_call()
                    # Snapshotted before execution: whether this call could only
                    # have named a posting an *earlier* call surfaced is the
                    # whole content of a "search then draft" chain.
                    visible_before = frozenset(visible)
                    requested = _referenced_job_ids(call.arguments)

                    message, surfaced, observed, ok = await self._execute(
                        call, tool_context
                    )
                    visible |= surfaced
                    evidence.update(observed)
                    transcript.append(message)
                    trace.tool_calls.append(
                        {
                            "tool": call.name,
                            "ok": ok,
                            "job_ids_requested": sorted(requested),
                            "used_prior_results": requested <= visible_before,
                        }
                    )

                    # Widen what the letter tool is allowed to write about as
                    # searches surface postings, within this turn only.
                    tool_context = ToolContext(
                        request_id=tool_context.request_id,
                        session_id=tool_context.session_id,
                        permissions=tool_context.permissions,
                        visible_job_ids=frozenset(visible),
                        extras=tool_context.extras,
                    )

        trace.elapsed_s = guard.elapsed_s
        record_agent_iteration(
            iterations=trace.iterations, reason=str(trace.termination)
        )
        log.info("agent.completed", **trace.as_log_fields())

        if not answer:
            answer = _fallback_message(trace.termination)

        return AgentOutcome(
            text=answer,
            trace=trace,
            messages=transcript,
            visible_job_ids=frozenset(visible),
            evidence=evidence,
        )

    # ------------------------------------------------------------------ #
    async def _step(
        self,
        transcript: list[Message],
        *,
        budget: RequestBudget,
        guard: LoopGuard,
        prompt_name: str | None,
        prompt_version: str | None,
    ) -> LLMResponse:
        """One model call, with the loop's remaining time as its timeout."""
        request = LLMRequest(
            messages=tuple(transcript),
            role=self._role,
            tools=self._registry.specs(),
            tool_choice="auto",
            # Never let a single call outlive the loop's own deadline.
            timeout_s=max(1.0, guard.remaining_time_s()),
            prompt_name=prompt_name,
            prompt_version=prompt_version,
        )
        response: LLMResponse = await self._client.generate(request, budget=budget)
        return response

    async def _execute(
        self,
        call: ToolCall,
        context: ToolContext,
    ) -> tuple[Message, frozenset[str], dict[str, dict[str, Any]], bool]:
        """Run one tool call, converting every failure into a readable observation.

        Nothing raises out of here. A tool failure the model can read and react
        to is strictly better than an exception that aborts the turn: the model
        can tell the user what went wrong, or try a different approach.

        The fourth element is whether the call succeeded, taken from the tool's
        own `ToolResult.ok` rather than inferred from its message text. Sniffing
        for the word "error" in a rendered string was close enough for a log
        line and not close enough for an evaluation assertion.
        """
        tool = self._registry.get(call.name)
        if tool is None:
            log.warning(
                "agent.unknown_tool",
                requested=call.name,
                available=self._registry.names(),
            )
            return (
                Message.tool_result(
                    tool_call_id=call.id,
                    name=call.name,
                    content=(
                        f"Error: {call.name!r} is not an available tool. "
                        f"Available tools: {', '.join(self._registry.names())}."
                    ),
                ),
                frozenset(),
                {},
                False,
            )

        try:
            result = await tool.invoke(call.arguments, context)
        except ToolInputError as exc:
            violations = exc.context.get("violations") or [exc.message]
            return (
                Message.tool_result(
                    tool_call_id=call.id,
                    name=call.name,
                    content=(
                        f"Error: invalid arguments for {call.name}. "
                        + "; ".join(str(v) for v in violations)
                        + ". Correct the arguments and try once more."
                    ),
                ),
                frozenset(),
                {},
                False,
            )
        except ToolExecutionError as exc:
            return (
                Message.tool_result(
                    tool_call_id=call.id,
                    name=call.name,
                    content=(
                        f"Error: {call.name} failed ({exc.error_code}). "
                        "Tell the user this step could not be completed."
                    ),
                ),
                frozenset(),
                {},
                False,
            )

        surfaced: set[str] = set()
        observed: dict[str, dict[str, Any]] = {}
        if isinstance(result.data, dict):
            surfaced.update(str(j) for j in result.data.get("job_ids", []))
            for job in result.data.get("jobs", []) or []:
                if isinstance(job, dict) and job.get("job_id"):
                    observed[str(job["job_id"])] = job

        content = result.content
        if len(content) > MAX_TOOL_RESULT_CHARS:
            content = content[:MAX_TOOL_RESULT_CHARS] + "\n[result truncated]"

        return (
            Message.tool_result(tool_call_id=call.id, name=call.name, content=content),
            frozenset(surfaced),
            observed,
            result.ok,
        )


def _referenced_job_ids(arguments: dict[str, Any]) -> frozenset[str]:
    """Postings a tool call names in its own arguments.

    Only the two argument shapes the tools declare, not a recursive scan: a
    speculative walk over arbitrary nesting would silently start counting
    strings that happen to look like ids. The values are still unvalidated model
    output at this point, hence the type checks on each one.
    """
    found: set[str] = set()
    single = arguments.get("job_id")
    if isinstance(single, str) and single:
        found.add(single)
    many = arguments.get("job_ids")
    if isinstance(many, list):
        found.update(str(item) for item in many if item)
    return frozenset(found)


def _fallback_message(reason: TerminationReason) -> str:
    """A deterministic, honest message for every non-answering termination.

    Each limit gets its own text. "Something went wrong" tells the user nothing
    and tells an operator reading a screenshot even less.
    """
    return {
        TerminationReason.MAX_ITERATIONS: (
            "I could not complete this request within the allowed number of "
            "steps. Try asking for one thing at a time -- for example, search "
            "for roles first, then ask for a cover letter."
        ),
        TerminationReason.TIMEOUT: (
            "This request took too long and was stopped. Please try again with "
            "a more specific query."
        ),
        TerminationReason.MAX_TOOL_CALLS: (
            "I used all the searches allowed for one request. Please narrow "
            "your query and try again."
        ),
        TerminationReason.BUDGET_EXCEEDED: (
            "This request exceeded its processing budget and was stopped. "
            "Please try a more specific query."
        ),
        TerminationReason.ERROR: (
            "I ran into a problem answering this. Please try again shortly."
        ),
    }.get(reason, "I could not complete this request.")
