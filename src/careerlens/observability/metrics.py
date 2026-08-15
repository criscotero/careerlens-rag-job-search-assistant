"""Prometheus metrics for the AI-specific operations.

Generic HTTP metrics (request count, status codes) are cheap and uninteresting;
what matters operationally here is the shape of model usage: how many calls, how
long they take, how many tokens and dollars they burn, how often we retry or
fall back, and whether retrieval is returning anything.

Histogram buckets are chosen for this workload -- an LLM call that returns in
under 200 ms is unusual, and one that takes over 30 s has hit the timeout -- so
the P95/P99 read off these buckets is meaningful rather than nominal.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

METRICS_CONTENT_TYPE = CONTENT_TYPE_LATEST

#: A dedicated registry keeps test runs from tripping over the global default
#: when modules are re-imported.
REGISTRY = CollectorRegistry(auto_describe=True)

_LLM_LATENCY_BUCKETS = (0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 60.0)
_RETRIEVAL_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)

# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
llm_requests = Counter(
    "careerlens_llm_requests_total",
    "LLM calls, by role, model and outcome.",
    labelnames=("role", "provider", "model", "outcome"),
    registry=REGISTRY,
)

llm_latency = Histogram(
    "careerlens_llm_latency_seconds",
    "Wall-clock latency of a single LLM call, including retries.",
    labelnames=("role", "model"),
    buckets=_LLM_LATENCY_BUCKETS,
    registry=REGISTRY,
)

llm_tokens = Counter(
    "careerlens_llm_tokens_total",
    "Tokens consumed, split by direction.",
    labelnames=("role", "model", "direction"),
    registry=REGISTRY,
)

llm_cost_usd = Counter(
    "careerlens_llm_cost_usd_total",
    "Estimated spend, computed from the price table in configs/models.yaml.",
    labelnames=("role", "model"),
    registry=REGISTRY,
)

llm_retries = Counter(
    "careerlens_llm_retries_total",
    "Retried LLM attempts, by the error class that triggered the retry.",
    labelnames=("role", "reason"),
    registry=REGISTRY,
)

llm_fallbacks = Counter(
    "careerlens_llm_fallbacks_total",
    "Times a degraded, non-LLM response was served instead of a model answer.",
    labelnames=("use_case", "reason"),
    registry=REGISTRY,
)

llm_cache_events = Counter(
    "careerlens_llm_cache_events_total",
    "Deterministic-completion cache hits and misses.",
    labelnames=("outcome",),
    registry=REGISTRY,
)

llm_in_flight = Gauge(
    "careerlens_llm_in_flight",
    "LLM calls currently awaiting a provider response.",
    registry=REGISTRY,
)

# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
retrieval_latency = Histogram(
    "careerlens_retrieval_latency_seconds",
    "Latency of a retrieval stage.",
    labelnames=("stage",),
    buckets=_RETRIEVAL_LATENCY_BUCKETS,
    registry=REGISTRY,
)

retrieval_results = Histogram(
    "careerlens_retrieval_results",
    "Number of postings returned after fusion, consolidation and reranking.",
    buckets=(0, 1, 2, 3, 5, 8, 13, 21),
    registry=REGISTRY,
)

retrieval_empty = Counter(
    "careerlens_retrieval_empty_total",
    "Retrievals that returned nothing above the relevance floor.",
    registry=REGISTRY,
)

# --------------------------------------------------------------------------- #
# Agent and tools
# --------------------------------------------------------------------------- #
agent_iterations = Histogram(
    "careerlens_agent_iterations",
    "Iterations consumed by the tool-calling loop before terminating.",
    buckets=(1, 2, 3, 4, 5, 6, 8, 10),
    registry=REGISTRY,
)

agent_terminations = Counter(
    "careerlens_agent_terminations_total",
    "How the agent loop ended: answered, limit, or error.",
    labelnames=("reason",),
    registry=REGISTRY,
)

tool_calls = Counter(
    "careerlens_tool_calls_total",
    "Tool invocations, by tool and outcome.",
    labelnames=("tool", "outcome"),
    registry=REGISTRY,
)

tool_latency = Histogram(
    "careerlens_tool_latency_seconds",
    "Tool execution latency.",
    labelnames=("tool",),
    buckets=_LLM_LATENCY_BUCKETS,
    registry=REGISTRY,
)

# --------------------------------------------------------------------------- #
# Grounding / safety
# --------------------------------------------------------------------------- #
grounding_checks = Counter(
    "careerlens_grounding_checks_total",
    "Citation-grounding verdicts on generated answers.",
    labelnames=("verdict",),
    registry=REGISTRY,
)

policy_blocks = Counter(
    "careerlens_policy_blocks_total",
    "Inputs or outputs rejected by a security policy.",
    labelnames=("policy",),
    registry=REGISTRY,
)


# --------------------------------------------------------------------------- #
# Recording helpers
# --------------------------------------------------------------------------- #
def record_llm_call(
    *,
    role: str,
    provider: str,
    model: str,
    outcome: str,
    latency_s: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
    retries: int = 0,
    retry_reason: str = "",
    cached: bool = False,
) -> None:
    """Record one completed LLM call. Never raises."""
    try:
        llm_requests.labels(role, provider, model, outcome).inc()
        llm_latency.labels(role, model).observe(latency_s)
        if input_tokens:
            llm_tokens.labels(role, model, "input").inc(input_tokens)
        if output_tokens:
            llm_tokens.labels(role, model, "output").inc(output_tokens)
        if cost_usd:
            llm_cost_usd.labels(role, model).inc(cost_usd)
        if retries:
            llm_retries.labels(role, retry_reason or "unknown").inc(retries)
        llm_cache_events.labels("hit" if cached else "miss").inc()
    except Exception:
        pass


def record_retrieval(
    *, stage: str, latency_s: float, result_count: int | None = None
) -> None:
    try:
        retrieval_latency.labels(stage).observe(latency_s)
        if result_count is not None:
            retrieval_results.observe(result_count)
            if result_count == 0:
                retrieval_empty.inc()
    except Exception:
        pass


def record_tool_call(*, tool: str, outcome: str, latency_s: float) -> None:
    try:
        tool_calls.labels(tool, outcome).inc()
        tool_latency.labels(tool).observe(latency_s)
    except Exception:
        pass


def record_agent_iteration(*, iterations: int, reason: str) -> None:
    try:
        agent_iterations.observe(iterations)
        agent_terminations.labels(reason).inc()
    except Exception:
        pass


def render_metrics() -> bytes:
    """Serialise the registry in Prometheus text format."""
    return generate_latest(REGISTRY)
