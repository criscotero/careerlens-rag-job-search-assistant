#!/usr/bin/env python
"""Run the evaluations.

    uv run python scripts/run_evals.py                   # retrieval only (free)
    uv run python scripts/run_evals.py --answers         # + answer quality
    uv run python scripts/run_evals.py --answers --judge # + LLM-as-judge
    uv run python scripts/run_evals.py --gate            # fail on regression

Retrieval evaluation is deterministic, needs no credentials, and gates CI.
Answer evaluation calls a provider; `--answers` against the real provider costs
money, and `CAREERLENS_LLM__PROVIDER=fake` runs the same path for free (which
verifies the harness, not the model).

Exit codes, which are the only part of this script CI reads:

    0   every requested case ran, every requested judgement was produced, and
        either no gate was asked for or the gate passed
    1   the run was incomplete -- a case errored, or a requested judgement did
        not happen -- **or** `--gate` was requested and a threshold or a
        deterministic answer check failed

Incompleteness fails regardless of `--gate`: a partial run reported as a whole
one is worse than no run. Deterministic answer failures are quality, so they
fail only under `--gate` -- which is what lets `make eval-offline` report the
fake provider's honest 75% and still exit 0.

Every run writes a JSON file to `evals/results/` containing the metrics *and*
the full configuration that produced them.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careerlens.config import get_settings  # noqa: E402
from careerlens.evaluation import (  # noqa: E402
    AnswerJudge,
    AnswerRunner,
    RetrievalRunner,
    dataset_summary,
    load_answer_cases,
    load_retrieval_cases,
)
from careerlens.evaluation.datasets import (  # noqa: E402
    ANSWER_DATASET,
    RETRIEVAL_DATASET,
)
from careerlens.evaluation.runners import answer_run_failures  # noqa: E402
from careerlens.exceptions import CareerLensError  # noqa: E402
from careerlens.observability import configure_logging  # noqa: E402
from careerlens.retrieval.indexing import open_index  # noqa: E402
from careerlens.retrieval.retriever import HybridRetriever  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", action="store_true", help="Also evaluate answers.")
    parser.add_argument(
        "--judge", action="store_true", help="Enable LLM-as-judge (implies --answers)."
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Exit non-zero if metrics fall below the configured thresholds.",
    )
    parser.add_argument("--label", default="hybrid", help="Name for this variant.")
    parser.add_argument(
        "--no-write", action="store_true", help="Do not write a result file."
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(level="WARNING", fmt="console", force=True)

    try:
        index = open_index(settings)
    except CareerLensError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: build the index with `make index`", file=sys.stderr)
        return 1

    retriever = HybridRetriever(index, settings.retrieval)
    exit_code = 0

    # ---------------------------------------------------------------- #
    # Retrieval
    # ---------------------------------------------------------------- #
    cases = load_retrieval_cases(settings.evaluation.dataset_dir / RETRIEVAL_DATASET)
    summary = dataset_summary(cases)

    print("=" * 74)
    print("RETRIEVAL EVALUATION")
    print("=" * 74)
    print(f"Index:    {index.size:,} chunks  (hybrid={index.hybrid_available})")
    print(f"Embedder: {index.embedder.name}")
    print(
        f"Cases:    {summary['cases']} "
        f"({summary['total_labels']} labels, "
        f"{summary['mean_relevant_per_query']} relevant/query avg, "
        f"{summary['empty_expected']} expect-empty)"
    )
    print(f"Strata:   {summary['by_category']}")
    print()

    runner = RetrievalRunner(retriever, settings)
    result, _ = runner.run(cases, label=args.label)
    _print_retrieval(result.summary)

    if not args.no_write:
        path = result.write(settings.evaluation.results_dir)
        print(f"\nWrote {path.relative_to(ROOT)}")

    if args.gate:
        exit_code |= _gate(result.summary, settings)

    # ---------------------------------------------------------------- #
    # Answers
    # ---------------------------------------------------------------- #
    if args.answers or args.judge:
        answer_code = asyncio.run(_run_answers(settings, retriever, args))
        exit_code |= answer_code

    return exit_code


async def _run_answers(settings, retriever, args) -> int:  # type: ignore[no-untyped-def]
    from careerlens.application.services.profile_service import ProfileService
    from careerlens.application.state import ConversationStore
    from careerlens.application.use_cases.answer_turn import AnswerTurn
    from careerlens.infrastructure.providers import build_providers
    from careerlens.llm.routing import RoutedLLMClient

    dataset_path = settings.evaluation.dataset_dir / ANSWER_DATASET
    try:
        cases = load_answer_cases(dataset_path)
    except CareerLensError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1

    print("\n" + "=" * 74)
    print("ANSWER EVALUATION")
    print("=" * 74)
    print(f"Provider: {settings.llm.provider}")
    print(f"Roles:    {settings.llm.roles}")
    print(f"Cases:    {dataset_summary(cases)}")
    if settings.llm.provider == "fake":
        print("\nNOTE: running against the deterministic fake provider. This")
        print("verifies the harness and the guardrails end to end; it does NOT")
        print("measure model quality. Set CAREERLENS_LLM__PROVIDER=openai with a")
        print("real key to measure that.")
    print()

    try:
        client = RoutedLLMClient(settings=settings, providers=build_providers(settings))
    except CareerLensError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    sessions = ConversationStore()
    runner = AnswerRunner(
        answer_turn=AnswerTurn(
            client=client,
            retriever=retriever,
            settings=settings,
            sessions=sessions,
        ),
        profile_service=ProfileService(
            client=client, max_resume_chars=settings.security.max_resume_chars
        ),
        settings=settings,
        judge=AnswerJudge(client=client, settings=settings) if args.judge else None,
    )

    try:
        result = await runner.run(cases)
    finally:
        await client.aclose()

    _print_answers(result.summary)

    for row in result.per_case:
        status = row.get("status", "errored")
        if status == "passed":
            continue
        failures = row.get("failures") or [row.get("error", "unknown")]
        label = "ERROR" if status == "errored" else "FAIL"
        print(f"\n  {label} {row['case_id']} ({row.get('category', '?')})")
        for failure in failures[:4]:
            print(f"       {failure}")

    if not args.no_write:
        path = result.write(settings.evaluation.results_dir)
        print(f"\nWrote {path.relative_to(ROOT)}")

    failures = answer_run_failures(result.summary, gate=args.gate)
    if failures:
        header = "GATE FAILED" if args.gate else "RUN INCOMPLETE"
        print(f"\n{header}:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1

    print("\nAnswer run complete: every requested case accounted for.")
    return 0


def _print_retrieval(summary: dict) -> None:  # type: ignore[type-arg]
    print(f"{'k':>4}  {'recall':>8} {'precision':>10} {'hit rate':>9} {'nDCG':>8}")
    print("-" * 74)
    for k in (1, 3, 5, 10):
        if f"recall@{k}" not in summary:
            continue
        print(
            f"{k:>4}  {summary[f'recall@{k}']:>8.3f} "
            f"{summary[f'precision@{k}']:>10.3f} "
            f"{summary[f'hit_rate@{k}']:>9.3f} {summary[f'ndcg@{k}']:>8.3f}"
        )
    print("-" * 74)
    print(
        f"MRR {summary['mrr']:.3f}   MAP {summary['map']:.3f}   "
        f"distinct jobs/query {summary['mean_distinct_jobs']:.1f}"
    )
    print(
        f"latency  p50 {summary['p50_latency_ms']:.0f}ms   "
        f"p95 {summary['p95_latency_ms']:.0f}ms"
    )
    if summary.get("empty_expected_cases"):
        print(
            f"expect-empty cases: {summary['empty_expected_cases']} "
            f"(mean returned {summary['empty_case_mean_returned']:.1f})"
        )


def _print_answers(summary: dict) -> None:  # type: ignore[type-arg]
    counts = summary["status_counts"]
    requested = summary["cases_requested"]
    cost = summary["cost_usd"]
    latency = summary["latency_ms"]

    print(
        f"Cases:                     {requested} requested "
        f"({counts['passed']} passed, {counts['failed']} failed, "
        f"{counts['errored']} errored)"
    )
    print(
        f"Deterministic pass rate:   {summary['deterministic_pass_rate']:.1%}"
        f"  (of {requested} requested)"
    )
    print(
        f"Ungrounded citation rate:  {summary['ungrounded_citation_rate']:.1%}"
        f"  (of {summary['cases_completed']} completed)"
    )
    distinct = summary["distinct_evidence_sets"]
    print(
        f"Distinct evidence sets:    {distinct} across "
        f"{summary['cases_completed']} completed cases"
        + (
            "  <- every case saw the same postings"
            if distinct <= 1 and summary["cases_completed"] > 1
            else ""
        )
    )
    print(
        f"Mean latency:              {summary['mean_latency_ms']:.0f} ms"
        f"  (wall clock, all {requested} attempts)"
    )
    print(
        f"  of which generation      {latency['generation_total']:.0f} ms total"
        + (
            f", judging {latency['judge_total']:.0f} ms total"
            if latency["judge_total"]
            else ""
        )
    )
    print(
        f"Total cost:                ${cost['total']:.4f}"
        f"  (generation ${cost['generation']:.4f}"
        f" + extraction ${cost['profile_extraction']:.4f}"
        f" + judge ${cost['judge']:.4f})"
    )
    print(f"Mean cost per case:        ${summary['mean_cost_per_case_usd']:.5f}")
    if not cost["fully_attributed"]:
        print(
            "  NOTE: a case errored, so the total is a lower bound -- spend "
            "before the exception is not visible here."
        )

    if "judge" in summary:
        judge = summary["judge"]
        print(
            f"\nLLM-as-judge ({judge['judge_model']}, "
            f"prompt {judge['judge_prompt_version']}, 1-5 scale):"
        )
        print(
            f"  scored {judge['scored']}/{judge['requested']} requested"
            + (f", {judge['missing']} MISSING" if judge["missing"] else "")
        )
        if judge["scored"]:
            print(
                f"  groundedness {judge['mean_groundedness']:.2f}   "
                f"correctness {judge['mean_correctness']:.2f}"
            )
            print(
                f"  relevance    {judge['mean_relevance']:.2f}   "
                f"completeness {judge['mean_completeness']:.2f}"
            )
            print(
                f"  unsupported claims per answer "
                f"{judge['mean_unsupported_claims']:.2f}"
            )
        else:
            print("  no judgements were produced, so no averages are reported.")
        print("  Averages are over scored cases only; see the missing count.")
        print("  See docs/evaluation.md for the limitations of these scores.")


def _gate(summary: dict, settings) -> int:  # type: ignore[no-untyped-def, type-arg]
    """Enforce the regression thresholds from configs/evaluation.yaml."""
    failures: list[str] = []
    thresholds = (
        ("recall@5", settings.evaluation.min_recall_at_5),
        ("mrr", settings.evaluation.min_mrr),
    )
    for name, minimum in thresholds:
        actual = summary.get(name, 0.0)
        if actual < minimum:
            failures.append(f"{name} {actual:.3f} < {minimum:.3f}")

    if failures:
        print("\nGATE FAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    print("\nGate passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
