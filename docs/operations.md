# Operations

## Running it

```bash
make setup && make index && make serve      # local
docker compose up --build                   # container, builds the index first
```

`docker compose up` works with no credentials: it defaults to the deterministic
fake provider. Set `OPENAI_API_KEY` and `CAREERLENS_LLM__PROVIDER=openai` for
real answers.

## Probes

| Endpoint | Answers | Failure means |
|---|---|---|
| `GET /health` | Is the process alive? | Restart the container |
| `GET /ready` | Can it serve traffic? | Remove from the load balancer |
| `GET /metrics` | Prometheus scrape | — |

These are split deliberately. A liveness probe that fails when a *dependency* is
down causes the orchestrator to restart a healthy container, which never fixes
the dependency and turns a partial outage into a full one. `/health` checks
nothing external; `/ready` reports per-component status and returns 503 when the
index is unavailable.

Both are unauthenticated — a probe that needs a credential fails during a key
rotation.

## Configuration

Three layers, lowest precedence first: field defaults → `configs/*.yaml` →
environment variables. Secrets come from the environment only.

```bash
CAREERLENS_RETRIEVAL__TOP_K_JOBS=8     # nested sections use __
CAREERLENS_LLM__PROVIDER=fake          # run with no credentials
```

`careerlens config` prints what the process actually resolved.
`GET /v1/admin/config` returns the same over HTTP, enumerating fields explicitly
so a secret added later cannot leak by default.

Production start-up **refuses to boot** on: empty `api_keys`, `*` in CORS
origins, `log_prompts` enabled, non-JSON logs, or the fake provider.

## Diagnosing a broken setup

```bash
make doctor
```

Checks the corpus, the credential, the prompt registry, both indexes, the
fingerprint match, and the golden datasets — and prints a remedy for each
failure. It exists because the two questions asked when this does not work are
"is the index built?" and "is a key configured?", and answering them should not
require reading source.

## Observability

Structured JSON logs, one object per line, every record carrying the ambient
`request_id`. Grep one id to reconstruct a whole request: its LLM calls with
model, prompt version, tokens and cost; its retrieval stages; its tool calls;
its guardrail verdict.

Metrics worth alerting on:

| Signal | Query | Why |
|---|---|---|
| Error rate | `rate(careerlens_llm_requests_total{outcome!="ok"}[5m])` | Provider health |
| Fallback rate | `rate(careerlens_llm_fallbacks_total[5m])` | Degradation before users complain |
| Ungrounded rate | `rate(careerlens_grounding_checks_total{verdict="ungrounded"}[5m])` | The guardrail firing |
| Empty retrieval | `rate(careerlens_retrieval_empty_total[5m])` | Corpus/query mismatch |
| Cost per request | `rate(careerlens_llm_cost_usd_total[5m]) / rate(careerlens_llm_requests_total[5m])` | Budget drift |
| P95 latency | `histogram_quantile(0.95, careerlens_llm_latency_seconds_bucket)` | User experience |
| Agent limits | `rate(careerlens_agent_terminations_total{reason!="answered"}[5m])` | Loop hitting ceilings |

## Runbook

**`/ready` returns 503, `/health` is fine.** The index is missing or its
fingerprint does not match the config. Run `make doctor`; if the fingerprint
mismatched, `make index-reset`.

**Every answer is `degraded: true`.** Check
`careerlens_llm_fallbacks_total` labels for the reason. `llm_rate_limited` means
lower `rate_limit_per_minute` or raise `max_concurrency` headroom;
`structured_output_invalid` means a prompt or schema change broke the contract —
check `prompt_version` in the logs.

**`grounded: false` appearing.** The guardrail is working. Investigate whether a
prompt change weakened the citation instruction, or whether retrieved context is
being truncated so aggressively that the model is citing postings dropped for
budget.

**Cost climbing.** Check `careerlens_llm_tokens_total{direction="input"}` per
role. The usual cause is retrieved context growing — verify
`context_char_budget` and `max_chunks_per_job`.

**Retrieval returning nothing for reasonable queries.** The relevance floor is
corpus- and embedder-specific. If the corpus changed materially, re-measure it
(see [evaluation.md](evaluation.md)) rather than lowering it blindly.

**After changing the embedding model or chunking.** `make index-reset` is
mandatory. The system will refuse to serve against a mismatched fingerprint,
which is the intended behaviour — the alternative is silently meaningless
results.

## A measured caveat: embedding is slow in the container

Query latency measured on the same code, same index, same machine:

| Environment | Embedding one query | `/v1/search` end to end |
|---|---|---|
| Host (macOS, arm64) | ~28 ms | ~40 ms |
| Container (Docker Desktop, arm64, native) | ~650 ms | ~1,000–3,000 ms |

Not emulation — the image is arm64 and the container reports `aarch64`. The
cause is visible in the container's own logs:

```
onnxruntime cpuid_info warning: Unknown CPU vendor. cpuinfo_vendor value: 0
```

onnxruntime cannot identify the CPU inside the Docker Desktop VM, so it falls
back to generic kernels instead of dispatching to NEON/SIMD paths.

The Dockerfile also caps the thread pools (`OMP_NUM_THREADS` and friends),
because sizing them from the host CPU count while the cgroup allows two is a
well-known way to oversubscribe. **That is a precaution, not a measured win.**
Across repeated runs the end-to-end figure moved between roughly 1 s and 3 s
with and without the caps — too noisy on this host to attribute anything to
them. It is recorded as an unverified change rather than presented as an
optimisation.

**This has not been verified on a Linux host**, where `/proc/cpuinfo` is
populated normally and the detection is expected to succeed. Treat the container
figure as a Docker-Desktop-on-macOS artifact until measured on the target
platform — and measure it there before sizing anything.

If it reproduces on Linux, the fixes in rough order of effort are: pin
onnxruntime execution-provider options explicitly, use a non-slim base image
with fuller CPU metadata, or move embedding to a hosted API (see ADR 0004,
which already flags that as the first thing to revisit).

## Deployment shape

```
Client → TLS terminator → careerlens container → /data volume (index)
                                │
                                └→ OpenAI API
```

One stateless-except-for-sessions container. Graceful shutdown drains in-flight
requests for 20 s. The index is a volume because it is derived from a corpus
that changes independently of the code; baking it into the image would tie an
index rebuild to an image rebuild.

The ONNX embedding model **is** baked in, so the container starts without
reaching the network.

Horizontal scaling needs shared session state and a shared rate limiter; see
[architecture.md](architecture.md), "What would change at scale".
