"""Retrieval metrics.

Implemented here rather than pulled from a library so the definitions are
explicit and unit-tested against hand-computed examples. Every one of these has
subtly different conventions in the wild, and a metric you cannot state
precisely is a metric you cannot act on.

All functions take a ranked list of retrieved ids and a set (or graded mapping)
of relevant ids, and are pure -- no I/O, no model, no global state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant documents appearing in the top k.

    Returns 0.0 when nothing is relevant. The alternative convention (1.0, "we
    found all zero of them") makes a case with no relevant documents inflate the
    average, which is the opposite of informative.
    """
    if not relevant:
        return 0.0
    found = len(set(retrieved[:k]) & relevant)
    return found / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction of the top k that is relevant.

    Divides by `k` rather than by `len(retrieved[:k])`. Dividing by what was
    actually returned would score a system that returns one correct result as
    perfect precision, hiding that it failed to fill the slots.
    """
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / k


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant document is in the top k.

    The user-facing question for this product: did the search surface *anything*
    useful? A user scanning six results does not care that recall was 0.33.
    """
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant document, or 0.0 if none is retrieved."""
    for position, identifier in enumerate(retrieved, start=1):
        if identifier in relevant:
            return 1.0 / position
    return 0.0


def average_precision(retrieved: Sequence[str], relevant: set[str]) -> float:
    """Mean of precision@i over the positions where a relevant document appears.

    Normalised by `len(relevant)`, not by the number found, so failing to
    retrieve a relevant document costs score -- which is the point.
    """
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for position, identifier in enumerate(retrieved, start=1):
        if identifier in relevant:
            hits += 1
            total += hits / position
    return total / len(relevant)


def dcg_at_k(retrieved: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """Discounted cumulative gain with the standard log2(rank + 1) discount."""
    return sum(
        gains.get(identifier, 0.0) / math.log2(position + 1)
        for position, identifier in enumerate(retrieved[:k], start=1)
    )


def ndcg_at_k(retrieved: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """nDCG@k: DCG normalised by the best achievable ordering.

    Graded rather than binary, which is why the golden set assigns relevance
    grades: for job search "this is exactly the role" and "this is adjacent and
    worth a look" are genuinely different, and a binary metric cannot express
    the difference between ranking them in the right order and the wrong one.
    """
    if not gains:
        return 0.0
    ideal_order = sorted(gains, key=lambda i: -gains[i])
    ideal = dcg_at_k(ideal_order, gains, k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved, gains, k) / ideal


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Metrics for a single query."""

    query_id: str
    recall: dict[int, float]
    precision: dict[int, float]
    hit_rate: dict[int, float]
    ndcg: dict[int, float]
    mrr: float
    average_precision: float
    retrieved_count: int
    relevant_count: int
    #: Distinct postings in the result. Directly measures the failure the old
    #: chunk-level retriever had: six slots filled by one verbose posting.
    distinct_jobs: int = 0
    latency_ms: float = 0.0

    def as_row(self) -> dict[str, float | int | str]:
        row: dict[str, float | int | str] = {
            "query_id": self.query_id,
            "mrr": round(self.mrr, 4),
            "map": round(self.average_precision, 4),
            "retrieved": self.retrieved_count,
            "relevant": self.relevant_count,
            "distinct_jobs": self.distinct_jobs,
            "latency_ms": round(self.latency_ms, 2),
        }
        for k in sorted(self.recall):
            row[f"recall@{k}"] = round(self.recall[k], 4)
            row[f"precision@{k}"] = round(self.precision[k], 4)
            row[f"hit_rate@{k}"] = round(self.hit_rate[k], 4)
            row[f"ndcg@{k}"] = round(self.ndcg[k], 4)
        return row


def evaluate_ranking(
    *,
    query_id: str,
    retrieved: Sequence[str],
    relevance: Mapping[str, float],
    k_values: Sequence[int] = (1, 3, 5, 10),
    latency_ms: float = 0.0,
) -> RetrievalMetrics:
    """Compute every metric for one query.

    `relevance` maps job_id to a graded score. Anything above 0 counts as
    relevant for the binary metrics.
    """
    relevant = {identifier for identifier, gain in relevance.items() if gain > 0}
    return RetrievalMetrics(
        query_id=query_id,
        recall={k: recall_at_k(retrieved, relevant, k) for k in k_values},
        precision={k: precision_at_k(retrieved, relevant, k) for k in k_values},
        hit_rate={k: hit_rate_at_k(retrieved, relevant, k) for k in k_values},
        ndcg={k: ndcg_at_k(retrieved, relevance, k) for k in k_values},
        mrr=reciprocal_rank(retrieved, relevant),
        average_precision=average_precision(retrieved, relevant),
        retrieved_count=len(retrieved),
        relevant_count=len(relevant),
        distinct_jobs=len(set(retrieved)),
        latency_ms=latency_ms,
    )


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Metrics averaged across a query set."""

    queries: int
    mean_recall: dict[int, float]
    mean_precision: dict[int, float]
    mean_hit_rate: dict[int, float]
    mean_ndcg: dict[int, float]
    mrr: float
    map_score: float
    mean_distinct_jobs: float
    p50_latency_ms: float
    p95_latency_ms: float

    def summary(self) -> dict[str, float | int]:
        summary: dict[str, float | int] = {
            "queries": self.queries,
            "mrr": round(self.mrr, 4),
            "map": round(self.map_score, 4),
            "mean_distinct_jobs": round(self.mean_distinct_jobs, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 1),
            "p95_latency_ms": round(self.p95_latency_ms, 1),
        }
        for k in sorted(self.mean_recall):
            summary[f"recall@{k}"] = round(self.mean_recall[k], 4)
            summary[f"precision@{k}"] = round(self.mean_precision[k], 4)
            summary[f"hit_rate@{k}"] = round(self.mean_hit_rate[k], 4)
            summary[f"ndcg@{k}"] = round(self.mean_ndcg[k], 4)
        return summary


def aggregate(results: Sequence[RetrievalMetrics]) -> AggregateMetrics:
    """Macro-average across queries.

    Macro rather than micro: every query counts equally, so a single query with
    many relevant documents cannot dominate the reported number.
    """
    if not results:
        return AggregateMetrics(
            queries=0,
            mean_recall={},
            mean_precision={},
            mean_hit_rate={},
            mean_ndcg={},
            mrr=0.0,
            map_score=0.0,
            mean_distinct_jobs=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
        )

    k_values = sorted(results[0].recall)

    def mean_of(attribute: str, k: int) -> float:
        # getattr erases the element type, so the sum is annotated explicitly.
        values: list[float] = [float(getattr(r, attribute)[k]) for r in results]
        return sum(values) / len(values)

    latencies = sorted(r.latency_ms for r in results)
    return AggregateMetrics(
        queries=len(results),
        mean_recall={k: mean_of("recall", k) for k in k_values},
        mean_precision={k: mean_of("precision", k) for k in k_values},
        mean_hit_rate={k: mean_of("hit_rate", k) for k in k_values},
        mean_ndcg={k: mean_of("ndcg", k) for k in k_values},
        mrr=sum(r.mrr for r in results) / len(results),
        map_score=sum(r.average_precision for r in results) / len(results),
        mean_distinct_jobs=sum(r.distinct_jobs for r in results) / len(results),
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
    )


def _percentile(sorted_values: list[float], percentile: float) -> float:
    """Nearest-rank percentile. Exact on small samples, unlike interpolation."""
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(percentile / 100 * len(sorted_values)))
    return float(sorted_values[min(rank, len(sorted_values)) - 1])
