# Architecture

## The shape of the system

```mermaid
flowchart TB
    subgraph clients[" "]
        USER([User])
        API_CLIENT([API client])
    end

    USER --> UI[Chainlit UI]
    API_CLIENT --> MW
    UI --> UC

    subgraph api["API layer"]
        MW[Middleware<br/>request id · body limit · rate limit · CORS]
        ROUTES[Routes<br/>auth · request/response schemas]
        MW --> ROUTES
    end

    ROUTES --> UC

    subgraph application["Application layer"]
        UC[AnswerTurn<br/>the one use case]
        STRAT{{select_strategy<br/>deterministic}}
        UC --> STRAT
    end

    STRAT -->|job search| WF[JobSearchWorkflow]
    STRAT -->|multi-step| AG[AgentLoop<br/>bounded]
    STRAT -->|general question| CHAT[career_chat]

    WF --> RET
    AG --> TOOLS[Tools<br/>validated schemas]
    TOOLS --> RET

    subgraph retrieval["Retrieval"]
        RET[HybridRetriever]
        DENSE[Dense · ONNX MiniLM]
        BM25[BM25 · in-memory]
        FUSE[RRF fusion]
        CONS[Consolidate to postings]
        RET --> DENSE & BM25 --> FUSE --> CONS
    end

    CONS --> CTX[build_context<br/>sanitise · budget · cite]
    CTX --> LLM

    subgraph llmlayer["LLM boundary"]
        LLM[RoutedLLMClient<br/>route · budget · cache · timeout · retry]
        PROV[Provider adapter]
        LLM --> PROV
    end

    PROV --> OPENAI[(OpenAI)]
    PROV --> FAKE[(Fake · deterministic)]

    LLM --> GUARD

    subgraph guardrails["Deterministic guardrails"]
        GUARD{{Citation grounding<br/>cited ⊆ retrieved}}
        CLAIM{{Claim support<br/>letter ⊆ profile}}
    end

    GUARD -->|pass| OUT([Answer + citations])
    GUARD -->|fail| WITHHELD([Answer withheld])

    DENSE -.-> STORE[(Chroma<br/>vectors + metadata)]
    BM25 -.-> LEX[(BM25 index)]

    UC -.-> STATE[(Conversation state<br/>bounded · TTL)]
    LLM -.-> OBS[Observability<br/>logs · metrics · spans]
    RET -.-> OBS
```

## Layers

Dependencies point inward. Nothing in `domain/` imports anything above it.

| Layer | Responsibility | Depends on |
|---|---|---|
| `api/` | HTTP: auth, rate limiting, wire schemas, error shaping | application |
| `ui/` | Chainlit demo shell | application |
| `application/` | Use cases, services, conversation state | agents, llm, retrieval, security, domain |
| `agents/` | Workflow, bounded agent loop, tools | llm, retrieval, security, domain |
| `llm/` | Provider-agnostic client, prompts, structured output | domain |
| `retrieval/` | Ingestion, chunking, hybrid search, context building | domain, infrastructure |
| `domain/` | Value objects and deterministic rules | nothing |
| `infrastructure/` | Provider adapters, vector stores | llm (types only) |
| `security/` | Untrusted input, output policies | domain, llm (schemas) |
| `observability/` | Structured logs, metrics, spans | nothing |
| `evaluation/` | Retrieval and answer harnesses | everything (it measures the system) |

Two rules make the layering worth having:

**`AnswerTurn` is the only entry point.** The API and the Chainlit UI both call
`AnswerTurn.execute()`. Neither contains orchestration logic, which is why they
cannot drift apart in behaviour, and why the whole system is testable without
HTTP.

**Probabilistic components are wrapped in deterministic ones.** Every arrow
between LLM steps in the diagram is code. The model never decides which path
runs, never validates its own output, and never sees a decision that retrieved
content could steer.

## Request path

A job-search turn, end to end:

```
POST /v1/chat
  │
  ├─ middleware        request id assigned; body size checked; rate limit
  ├─ auth              bearer token, constant-time comparison
  ├─ validate          query length, session id format
  │
  ├─ AnswerTurn.execute()
  │    ├─ RequestBudget created      60k tokens / $0.10 / 12 calls
  │    ├─ understand()               ── LLM call 1 ── → SearchIntent (schema)
  │    ├─ select_strategy()          pure function of typed fields
  │    │
  │    └─ JobSearchWorkflow.run()
  │         ├─ retrieve()            dense + BM25 → RRF → consolidate → floor
  │         ├─ build_context()       sanitise, budget, render with job_ids
  │         ├─ explain_match()       skill overlap computed in code
  │         ├─ generate()            ── LLM call 2 ── → GroundedAnswer (schema)
  │         └─ enforce_grounding()   cited job_ids ⊆ retrieved job_ids
  │
  └─ response          answer, citations, usage, grounded flag, request_id
```

Two model calls. Everything between them is deterministic.

## What runs where

One process. Two if you count the index build, which is a separate one-shot job.

```
┌──────────────────────────────────────────┐
│  careerlens container                    │
│                                          │
│  uvicorn ── FastAPI ── AnswerTurn        │
│                │                         │
│                ├── ONNX MiniLM (in-proc) │
│                ├── BM25 index  (in-mem)  │
│                └── Chroma      (embedded)│
│                       │                  │
└───────────────────────┼──────────────────┘
                        │
                  /data volume
                  (derived index)
                        │
                   ┌────┴────┐
                   │ indexer │  one-shot, runs before the API
                   └─────────┘
```

No vector-database server, no cache, no message queue, no relational store. Each
would be infrastructure without a requirement; see
[ADR 0005](decisions/0005-embedded-chroma.md).

## State

Five kinds, deliberately kept apart:

| Kind | Lives in | Lifetime | Bounded by |
|---|---|---|---|
| Request | `RequestBudget`, trace context | One request | Tokens, cost, calls |
| Conversation | `ConversationStore` | 1 h idle TTL | 6 turns, 4k chars/turn, 1000 sessions |
| Workflow | `WorkflowResult`, `AgentTrace` | One turn | — |
| Retrieval context | `BuiltContext` | One turn | 9,000 chars |
| Persistent user memory | **not implemented** | — | — |

Conversation state is bounded three ways, and the prompt only ever receives the
most recent turns within a character budget. Token cost per turn is therefore
flat rather than growing over a session — which was the concrete failure in the
original design, where the whole transcript went into every prompt.

Persistent memory is absent on purpose: it would mean storing resume content
across sessions, which needs a retention policy, a deletion path, and encryption
at rest. None of that is built, so nothing is stored.

## What would change at scale

Written down rather than built, because the current workload does not require
it. Roughly in the order the constraints would bind:

| Constraint | Symptom | Change |
|---|---|---|
| **Horizontal scaling** | Two replicas, two divergent conversation stores; per-replica rate limits multiply | Move `ConversationStore` and the rate limiter to Redis |
| **Index writes** | Rebuilding the index while serving | Blue/green index directories, swap the fingerprint |
| **Corpus > ~1M chunks** | BM25 no longer fits in memory; `all_documents()` too slow | OpenSearch or pgvector + a real lexical index |
| **Embedding throughput** | Query latency dominated by CPU embedding | Batch endpoint, or a hosted embedding API |
| **Cost at volume** | Per-request cost visible in the metrics | Semantic caching; smaller model for `extract` |
| **Multi-tenancy** | Cross-tenant retrieval | Tenant id as a mandatory metadata filter, enforced below the retriever |

The seams for the first three already exist: `VectorStore` is a protocol,
`ConversationStore` is injected, and the index fingerprint makes a swap safe.

## Failure behaviour

Every one of these is exercised by a test.

| Failure | Behaviour |
|---|---|
| Provider unavailable | Bounded retry with jittered backoff, then an honest message; `degraded: true` |
| Rate limited | Retried as transient; surfaces as 429 with `Retry-After` if it persists |
| Model returns invalid JSON | One repair round trip, then a degraded answer listing retrieved postings |
| Model output truncated | Detected via `finish_reason`, not retried identically, reported as truncation |
| Prompt exceeds context | Caught before the network by a pre-flight token check |
| Retrieval returns nothing | Answer says so and sets `insufficient_context`; no padding |
| Retrieval returns irrelevant results | Calibrated relevance floor drops them; generator may still decline |
| Index missing | `/health` 200, `/ready` 503, endpoints return 503 with a remedy |
| Index built with a different embedder | Refuses to serve; fingerprint mismatch is fatal |
| Tool fails | Reported to the model as an observation so it can tell the user honestly |
| Tool arguments invalid | Rejected before execution; the violations are fed back for one correction |
| Agent cannot finish | Terminates at a checked limit with a message specific to that limit |
| Budget exhausted | Request stops; partial spend is recorded |
| Adversarial input | Sanitised, prompt states the trust boundary, grounding enforced in code |
| Ungrounded citation | Answer withheld and replaced; `grounded: false` |

## Related

- [AI system design](ai-system-design.md) — model choices, prompts, context
- [Evaluation](evaluation.md) — methodology and measured results
- [Security](security.md) — threat model and controls
- [Operations](operations.md) — deployment, probes, metrics, runbook
- [Decisions](decisions/) — ADRs
