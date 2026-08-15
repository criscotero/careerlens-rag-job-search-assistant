# Cost and latency

## Where the money goes

Two model calls per job-search turn. Embeddings are local and free.

| Component | Cost | Note |
|---|---|---|
| Query understanding | ~1 call, ~500 in / ~120 out | gpt-4o-mini |
| Answer generation | ~1 call, ~3,000 in / ~500 out | Dominated by retrieved context |
| Resume extraction | ~1 call, ~5,000 in / ~400 out | **Once per session**, not per turn |
| Embeddings | $0 | Local ONNX |
| Retrieval | $0 | Local compute |

### Estimated per-request cost

At gpt-4o-mini list prices ($0.15/M input, $0.60/M output, taken 2026-08-14):

| Operation | Input | Output | Cost |
|---|---|---|---|
| Job-search turn | ~3,500 | ~620 | **~$0.0009** |
| Resume extraction (once) | ~5,000 | ~400 | ~$0.0010 |
| Cover letter | ~2,500 | ~450 | ~$0.0007 |
| Agent turn (search + letter) | ~9,000 | ~1,200 | ~$0.0021 |

These are **estimates from the token accounting**, not billed figures. The system
computes the same numbers at runtime from the price table in
`configs/models.yaml` and returns them in every response's `usage` block, so the
real distribution is observable rather than assumed.

### At representative traffic

| Traffic | Turns/month | Estimated LLM cost |
|---|---|---|
| Portfolio demo | 1,000 | ~$1 |
| Small pilot (100 DAU × 5 turns) | 15,000 | ~$14 |
| 1,000 DAU × 5 turns | 150,000 | ~$135 |

Plus hosting. The container needs ~600 MB RAM (the ONNX model is ~200 MB
resident) and no GPU, so a small always-on instance is around $10–20/month.

### Why the cheap model

`gpt-4o` is roughly 17x the input cost of `gpt-4o-mini`. The design choice was
to spend the effort on retrieval instead:

* the answer prompt receives postings selected by a hybrid retriever with
  P@1 0.853, and a deterministic skill-overlap analysis computed in code;
* the output is schema-constrained, so the model is filling a structure rather
  than deciding one;
* every citation is verified afterwards.

A stronger model would produce better prose. It would not produce better
*retrieval*, and retrieval is what determines whether the answer can be right at
all. `gpt-4o` remains one config line away if answer-quality evaluation shows
the generator is the bottleneck.

### Cost controls

| Control | Default | Enforced by |
|---|---|---|
| Per-request token budget | 60,000 | `RequestBudget`, checked before every call |
| Per-request cost budget | $0.10 | Same |
| Per-request call budget | 12 | Same |
| Output cap | 1,024 tokens | Tightest of request, config, model |
| Agent iterations | 4 | `LoopGuard` |
| Agent tool calls | 6 | `LoopGuard` |
| Rate limit | 30/min/caller | Middleware |
| Context budget | 9,000 chars | `build_context` |
| Conversation history | 6 turns, char-capped | `ConversationStore` + `render_conversation` |
| Deterministic cache | 512 entries | Temperature-0 requests only |

The history bound matters for cost specifically: the original design put the
entire transcript into every prompt, so cost per turn grew over a session. Here
it is flat.

## Latency

Retrieval, measured (`make benchmark`), local CPU, single process:

| Configuration | p50 | p95 |
|---|---|---|
| Configured default (hybrid, no rerank) | 46 ms | 147 ms |
| Forced rerank on | 690 ms | 785 ms |
| Dense only | 62 ms | 114 ms |

These are host figures. **Inside a container on Docker Desktop the same query
costs ~1,000 ms**, because onnxruntime fails to identify the CPU and falls back
to generic kernels; see docs/operations.md for the measurement and what is and
is not known about it.

Retrieval is not the bottleneck — the LLM call is. A full turn is dominated by
two provider round trips, typically 1–3 s in total. Retrieval's tens of
milliseconds are the floor beneath that.

Query embedding dominates retrieval latency at ~35 texts/second on CPU, which is
also why capping the reranker's candidate pool mattered: reranking all 60 fused
candidates cost ~1.5 s.

## Metrics

Everything above is observable in production, not just estimated:

```
careerlens_llm_cost_usd_total{role,model}          spend by role
careerlens_llm_tokens_total{role,model,direction}  token flow
careerlens_llm_latency_seconds{role,model}         P50/P95/P99 buckets
careerlens_llm_requests_total{...,outcome}         success and error rates
careerlens_llm_cache_events_total{outcome}         cache hit rate
careerlens_llm_fallbacks_total{use_case,reason}    degradation rate
careerlens_retrieval_latency_seconds{stage}        per-stage retrieval timing
careerlens_agent_iterations                        loop depth distribution
```

Cost per request is `rate(careerlens_llm_cost_usd_total[5m]) /
rate(careerlens_llm_requests_total[5m])`.

## Refreshing the price table

Prices in `configs/models.yaml` were taken from the provider's published pricing
on **2026-08-14** and will drift. To refresh: update `input_usd_per_mtok` and
`output_usd_per_mtok`, run `make test` (the cost arithmetic is unit-tested
against hand-computed values), and update this document's date.

Treat provider billing as truth and these numbers as the operational signal.
