#!/usr/bin/env python
"""Benchmark retrieval variants and measure latency.

    uv run python scripts/benchmark.py --ablation     # dense vs lexical vs hybrid
    uv run python scripts/benchmark.py --sweep-k      # chunks-per-job sweep
    uv run python scripts/benchmark.py --latency      # latency profile by stage

The ablation is the point. Every claim this project makes about its retrieval
design -- that hybrid beats either arm alone, that consolidating chunks into
postings fixes result diversity, that reranking is worth its latency -- is
either measured here or is not made.

Variants that require re-embedding the corpus (chunk size, embedding model) are
out of scope: they need a rebuilt index, so they are a `make index` away rather
than a flag. The variants here are all query-time and share one index.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careerlens.config import get_settings  # noqa: E402
from careerlens.evaluation import (  # noqa: E402
    RetrievalRunner,
    aggregate,
    load_retrieval_cases,
)
from careerlens.evaluation.datasets import RETRIEVAL_DATASET  # noqa: E402
from careerlens.exceptions import CareerLensError  # noqa: E402
from careerlens.observability import configure_logging  # noqa: E402
from careerlens.retrieval.indexing import open_index  # noqa: E402
from careerlens.retrieval.retriever import (  # noqa: E402
    HybridRetriever,
    RetrievalRequest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true", help="Compare retrievers.")
    parser.add_argument("--sweep-k", action="store_true", help="Sweep chunks per job.")
    parser.add_argument("--latency", action="store_true", help="Latency profile.")
    parser.add_argument("--all", action="store_true", help="Run everything.")
    args = parser.parse_args(argv)

    if not (args.ablation or args.sweep_k or args.latency or args.all):
        args.all = True

    settings = get_settings()
    configure_logging(level="ERROR", fmt="console", force=True)

    try:
        index = open_index(settings)
    except CareerLensError as exc:
        print(f"error: {exc}\nhint: run `make index`", file=sys.stderr)
        return 1

    cases = load_retrieval_cases(settings.evaluation.dataset_dir / RETRIEVAL_DATASET)
    print(f"Corpus index: {index.size:,} chunks   Golden set: {len(cases)} queries")
    print(f"Embedder:     {index.embedder.name}\n")

    if args.ablation or args.all:
        _ablation(index, settings, cases)
    if args.sweep_k or args.all:
        _sweep_chunks_per_job(index, settings, cases)
    if args.latency or args.all:
        _latency(index, settings, cases)
    return 0


def _variant(settings: Any, **overrides: Any) -> Any:
    """A copy of the retrieval settings with fields overridden."""
    return settings.retrieval.model_copy(update=overrides)


def _evaluate(index: Any, settings: Any, cases: Any, retrieval_settings: Any) -> Any:
    retriever = HybridRetriever(index, retrieval_settings)
    runner = RetrievalRunner(retriever, settings)
    _, scored = runner.run(cases, label="variant")
    return aggregate(scored)


def _ablation(index: Any, settings: Any, cases: Any) -> None:
    """Dense-only vs lexical-only vs hybrid, plus the effect of reranking."""
    print("=" * 88)
    print("ABLATION -- which parts of the retrieval design earn their place")
    print("=" * 88)

    variants: list[tuple[str, Any]] = [
        (
            "dense only",
            _variant(settings, hybrid_enabled=False, rerank_enabled=False),
        ),
        (
            "lexical only (BM25)",
            _variant(
                settings, hybrid_enabled=True, dense_candidates=1, rerank_enabled=False
            ),
        ),
        (
            "hybrid (RRF)",
            _variant(settings, hybrid_enabled=True, rerank_enabled=False),
        ),
        (
            "hybrid + MMR rerank",
            _variant(settings, hybrid_enabled=True, rerank_enabled=True),
        ),
        (
            "hybrid + MMR, 1 chunk/job",
            _variant(
                settings, hybrid_enabled=True, rerank_enabled=True, max_chunks_per_job=1
            ),
        ),
    ]

    print(
        f"{'variant':<28}{'P@1':>7}{'P@5':>7}{'R@5':>7}"
        f"{'nDCG@5':>8}{'MRR':>7}{'MAP':>7}{'p95 ms':>9}"
    )
    print("-" * 88)

    for label, retrieval_settings in variants:
        metrics = _evaluate(index, settings, cases, retrieval_settings)
        summary = metrics.summary()
        print(
            f"{label:<28}"
            f"{summary.get('precision@1', 0):>7.3f}"
            f"{summary.get('precision@5', 0):>7.3f}"
            f"{summary.get('recall@5', 0):>7.3f}"
            f"{summary.get('ndcg@5', 0):>8.3f}"
            f"{summary['mrr']:>7.3f}"
            f"{summary['map']:>7.3f}"
            f"{summary['p95_latency_ms']:>9.0f}"
        )
    print()
    print("Reading this table: 'lexical only' is approximated by starving the")
    print("dense arm to a single candidate rather than removing it, so its row is")
    print("a lower bound on a true BM25-only system, not an exact measurement.")
    print()


def _sweep_chunks_per_job(index: Any, settings: Any, cases: Any) -> None:
    """How many chunks per posting to keep.

    This is the parameter that fixed the original system's worst behaviour --
    six results that were all the same job -- so it is worth showing the curve
    rather than asserting the chosen value.
    """
    print("=" * 88)
    print("SWEEP -- max_chunks_per_job")
    print("=" * 88)
    print(
        f"{'chunks/job':<14}{'P@5':>7}{'nDCG@5':>8}{'MRR':>7}"
        f"{'distinct jobs':>15}{'p95 ms':>9}"
    )
    print("-" * 88)

    for value in (1, 2, 3, 4):
        metrics = _evaluate(
            index, settings, cases, _variant(settings, max_chunks_per_job=value)
        )
        summary = metrics.summary()
        print(
            f"{value:<14}"
            f"{summary.get('precision@5', 0):>7.3f}"
            f"{summary.get('ndcg@5', 0):>8.3f}"
            f"{summary['mrr']:>7.3f}"
            f"{summary['mean_distinct_jobs']:>15.1f}"
            f"{summary['p95_latency_ms']:>9.0f}"
        )
    print()


def _latency(index: Any, settings: Any, cases: Any) -> None:
    """Latency by stage, and the cost of reranking.

    Retrieval latency is entirely local compute here -- no network, no paid API.
    Which means it is also the floor on end-to-end latency before the LLM call.
    """
    print("=" * 88)
    print("LATENCY")
    print("=" * 88)

    queries = [case.query for case in cases]
    configurations = [
        ("configured default", _variant(settings)),
        ("forced rerank on", _variant(settings, rerank_enabled=True)),
        (
            "dense only, no rerank",
            _variant(settings, hybrid_enabled=False, rerank_enabled=False),
        ),
    ]

    print(f"{'configuration':<26}{'p50':>8}{'p95':>8}{'max':>8}{'mean':>8}")
    print("-" * 88)

    for label, retrieval_settings in configurations:
        retriever = HybridRetriever(index, retrieval_settings)
        retriever.retrieve(RetrievalRequest(query="warmup"))  # load caches

        samples: list[float] = []
        for query in queries:
            started = time.perf_counter()
            retriever.retrieve(RetrievalRequest(query=query))
            samples.append((time.perf_counter() - started) * 1000.0)

        samples.sort()
        print(
            f"{label:<26}"
            f"{_pct(samples, 50):>8.0f}"
            f"{_pct(samples, 95):>8.0f}"
            f"{samples[-1]:>8.0f}"
            f"{statistics.mean(samples):>8.0f}"
        )

    print("\nAll figures are milliseconds, single process, no warm cache between")
    print("queries. Embedding dominates: the reranker embeds up to")
    print(f"{settings.retrieval.rerank_candidates} candidate postings per query.")
    print()


def _pct(sorted_values: list[float], percentile: float) -> float:
    if not sorted_values:
        return 0.0
    import math

    rank = max(1, math.ceil(percentile / 100 * len(sorted_values)))
    return sorted_values[min(rank, len(sorted_values)) - 1]


if __name__ == "__main__":
    raise SystemExit(main())
