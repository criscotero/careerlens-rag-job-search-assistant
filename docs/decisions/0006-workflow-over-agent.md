# 6. A deterministic workflow by default; an agent only where justified

**Status:** Accepted · **Date:** 2026-08-14

## Context

The original system exposed an agent as one of three chat profiles. The agent
had two tools and an `AgentExecutor` with `early_stopping_method="force"` but
**no `max_iterations`**. Nothing bounded the loop except the model deciding to
stop.

More fundamentally: for a plain job search, the agent was solving a problem that
did not exist. The steps are always the same — understand the query, retrieve,
generate, verify — and letting a model decide that sequence adds a planning
round trip, a tool-call round trip, and the possibility of it deciding not to
search at all.

## Decision

Route deterministically, in `agents/policies.select_strategy()`:

```
SearchIntent.is_job_search == false   →  CHAT      no retrieval at all
wants_cover_letter and has profile    →  AGENT     bounded tool loop
otherwise                             →  WORKFLOW  fixed pipeline
```

The routing decision reads a structured `SearchIntent` — it is a pure function
of typed fields, not a model's opinion about which path to take.

**An agent is justified only when the number and order of steps genuinely
depends on what earlier steps return.** Here that is one request shape: "find me
a role and write the cover letter", where the letter's input is the search's
output and the model must choose which result to write about.

Every limit on the loop is enforced in `agents/workflows/agent_loop.py`:

| Limit | Default | Enforced by |
|---|---|---|
| Iterations | 4 | `LoopGuard.check()` before each turn |
| Wall clock | 45 s | `LoopGuard`, and each call's timeout is capped by remaining time |
| Tool calls | 6 | Checked before each invocation |
| Tokens | 60,000 | `RequestBudget`, charged per call |
| Cost | $0.10 | `RequestBudget` |
| Tool allowlist | 2 tools | `ToolRegistry`; anything else is refused and reported back |

## Alternatives considered

**Agent for everything.** Simpler to describe, worse in every measurable way:
more latency, more cost, less predictable, and retrieval quality becomes
unmeasurable because retrieval happens inside a tool the model may or may not
call.

**Workflow for everything.** Would work, at the cost of turning "find a role and
write the letter" into two user turns. The agent path is small and bounded
enough to be worth keeping for that.

**Let the model choose the strategy.** Adds a model call to decide something two
boolean fields already determine, and makes the routing steerable by injected
content.

## Consequences

**Good.** The common path costs exactly two model calls and cannot skip
retrieval. It is evaluable stage by stage — the retrieval evaluation measures
the middle of this pipeline directly.

**Good.** The agent loop provably terminates. Every path either answers or hits
a checked limit, and each limit has its own honest user-facing message.

**Bad.** Two code paths to maintain and test.

**Cost, not correctness (updated).** The agent path was originally the *less
verified* of the two: the workflow returns `GroundedAnswer`, so every citation is
set-checked, while the agent answered in prose and its check could only match job
ids written out literally — an answer naming "the Senior SRE role at Northwind"
without an id was ungrounded in principle and undetectable in practice.

That asymmetry has been closed. The loop still answers in prose, because mixing
tool calling with strict structured output is poorly supported across providers,
but a synthesis step (`agent_synthesis` prompt) restructures the result into the
same schema the workflow returns, and both paths then run through the identical
`enforce_grounding` check. The evidence block given to synthesis is built from
what the tools actually returned, not from the loop's prose, so it cannot inherit
a fabricated posting.

The remaining cost is one extra model call on the agent path — already the more
expensive and less common path. If synthesis fails for any reason, the turn falls
back to the prose answer and the older check, and reports `degraded: true` rather
than silently serving a less-verified answer.
