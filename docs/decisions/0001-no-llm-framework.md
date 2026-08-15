# 1. Use provider SDKs directly instead of an LLM framework

**Status:** Accepted · **Date:** 2026-08-14

## Context

The original implementation was built on LangChain: `ChatOpenAI`,
`PromptTemplate`, `LCEL` chains, `Chroma` wrapper, `RecursiveCharacterTextSplitter`,
and `AgentExecutor`. That is a normal starting point and it got the project
working quickly.

It also made several things structurally difficult:

* **Timeouts and retries.** `ChatOpenAI` was constructed at four separate call
  sites with no timeout and no retry policy. There was nowhere to put one that
  would apply to all of them.
* **Token and cost accounting.** Usage metadata was discarded by the chain
  abstraction. The system could not answer "what did that request cost?".
* **Structured output.** Every chain ended in `StrOutputParser()`, so downstream
  code received prose and had to guess at its shape.
* **Agent bounds.** `AgentExecutor` was constructed with
  `early_stopping_method="force"` but **no `max_iterations`**. Nothing bounded
  the loop except the model choosing to stop.
* **Debuggability.** A failure inside a `|`-composed chain surfaced as a
  stack trace through several layers of framework indirection.

## Decision

Remove the framework. Depend on the OpenAI SDK directly, on `chromadb`
directly, and write the ~600 lines that the framework was providing:

* `llm/client.py` — provider-agnostic request/response types
* `llm/routing.py` — the one place a provider is called
* `llm/prompts/` — versioned prompt templates
* `retrieval/chunking.py` — a job-posting-aware splitter
* `agents/workflows/agent_loop.py` — a bounded tool-calling loop

## Alternatives considered

**Keep LangChain and add the missing pieces around it.** Possible, but the
result is a wrapper around a wrapper: to enforce a timeout you would still have
to reach through `ChatOpenAI`'s constructor, and to count tokens you would have
to attach a callback handler. The abstraction is not paying rent.

**Move to LlamaIndex or a lighter framework.** Same trade, different vendor.
The problem is not which framework, it is that the framework's abstraction
boundary is in a different place from where this system needs its boundary.

## Consequences

**Good.** Every model call goes through one function that enforces a timeout, a
retry policy, a token budget, a cost budget, and a concurrency limit. Usage and
cost are recorded on every response. The agent loop has four checked limits.
The dependency tree lost five packages and the virtualenv went from 1.9 GB to
453 MB, largely because dropping the framework also dropped the torch
requirement (see ADR 0004).

**Bad.** More code to own and test. Around 600 lines that a framework would
otherwise provide, and the burden of keeping the OpenAI adapter current as the
SDK evolves — which is why `tests/contract/` exists and pins the wire format.

**Neutral.** Onboarding is different rather than harder: a reader who knows
LangChain has to read our code, but a reader who does not has less to learn.
