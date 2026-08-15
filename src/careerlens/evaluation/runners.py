"""Evaluation runners.

Two of them, deliberately separate:

`RetrievalRunner` is deterministic, free, and needs no credentials -- local
embeddings against a committed dataset. It runs in CI and gates merges.

`AnswerRunner` calls a provider and costs money. It is manually triggered, and
its results are written with the exact configuration that produced them so a
number in a report can be traced to a run.

Both write a `RunResult` carrying the full configuration alongside the metrics.
An evaluation number without the configuration that produced it is not
reproducible, and therefore not evidence.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from careerlens import __version__
from careerlens.config import Settings
from careerlens.evaluation.datasets import AnswerCase, RetrievalCase
from careerlens.evaluation.evaluators import (
    JUDGE_LIMITATIONS,
    DeterministicReport,
    evaluate_deterministic,
    hallucination_rate,
    pass_rate,
)
from careerlens.evaluation.metrics import (
    AggregateMetrics,
    RetrievalMetrics,
    aggregate,
    evaluate_ranking,
)
from careerlens.llm.prompts import get_registry
from careerlens.llm.reliability import RequestBudget
from careerlens.observability import get_logger
from careerlens.retrieval.retriever import HybridRetriever, RetrievalRequest

log = get_logger(__name__)


@dataclass(slots=True)
class RunResult:
    """One evaluation run: what was measured, how, and with what configuration."""

    run_id: str
    kind: str
    started_at: str
    duration_s: float
    config: dict[str, Any]
    summary: dict[str, Any]
    per_case: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def write(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.kind}_{self.run_id}.json"
        path.write_text(
            json.dumps(asdict(self), indent=2, default=str), encoding="utf-8"
        )
        return path


def _run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
class RetrievalRunner:
    """Measures retrieval quality against the golden set.

    `top_k` for measurement is decoupled from the application's `top_k_jobs`:
    metrics are reported at several k, so retrieval fetches enough to compute
    all of them. Measuring at the application's k would make @10 unmeasurable.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        settings: Settings,
        *,
        measure_k: int = 10,
    ) -> None:
        self._retriever = retriever
        self._settings = settings
        self._measure_k = max(measure_k, *settings.evaluation.retrieval_k_values)

    def run(
        self,
        cases: list[RetrievalCase],
        *,
        label: str = "hybrid",
        disable_filters: bool = True,
    ) -> tuple[RunResult, list[RetrievalMetrics]]:
        """Evaluate every case.

        Filters are disabled by default: this measures *ranking*, and a filter
        that removes a relevant posting before ranking confounds the two. Filter
        behaviour is tested separately, in the integration suite.
        """
        started = time.perf_counter()
        started_at = datetime.now(UTC).isoformat()

        scored: list[RetrievalMetrics] = []
        rows: list[dict[str, Any]] = []
        # Tracked separately: on these, returning *nothing* is the correct
        # answer, so ranking metrics are undefined and averaging them in would
        # drag every reported number toward zero for the wrong reason.
        empty_cases: list[dict[str, Any]] = []

        for case in cases:
            query_started = time.perf_counter()
            result = self._retriever.retrieve(
                RetrievalRequest(
                    query=case.query,
                    top_k=self._measure_k,
                    disable_filters=disable_filters,
                )
            )
            latency_ms = (time.perf_counter() - query_started) * 1000.0
            retrieved = [job.job_id for job in result.jobs]

            if case.expects_empty:
                empty_cases.append(
                    {
                        "query_id": case.query_id,
                        "query": case.query,
                        "returned": len(retrieved),
                        "top_result": retrieved[0] if retrieved else None,
                        "latency_ms": round(latency_ms, 2),
                    }
                )
                continue

            metrics = evaluate_ranking(
                query_id=case.query_id,
                retrieved=retrieved,
                relevance=case.relevance,
                k_values=tuple(self._settings.evaluation.retrieval_k_values),
                latency_ms=latency_ms,
            )
            scored.append(metrics)
            rows.append(
                {
                    **metrics.as_row(),
                    "query": case.query,
                    "category": case.category,
                    "top_5": retrieved[:5],
                }
            )

        aggregated = aggregate(scored)
        duration = time.perf_counter() - started

        summary: dict[str, Any] = {
            "variant": label,
            **aggregated.summary(),
            "empty_expected_cases": len(empty_cases),
            # A system with no relevance floor returns k results for every query
            # including nonsense ones. This records what actually happened.
            "empty_case_mean_returned": (
                round(sum(c["returned"] for c in empty_cases) / len(empty_cases), 2)
                if empty_cases
                else 0.0
            ),
        }

        run_result = RunResult(
            run_id=_run_id(),
            kind="retrieval",
            started_at=started_at,
            duration_s=duration,
            config=self._config(label),
            summary=summary,
            per_case=[*rows, {"empty_expected": empty_cases}],
        )
        log.info("eval.retrieval_complete", **summary)
        return run_result, scored

    def _config(self, label: str) -> dict[str, Any]:
        r = self._settings.retrieval
        c = self._settings.chunking
        return {
            "variant": label,
            "careerlens_version": __version__,
            "python": platform.python_version(),
            "corpus": str(self._settings.corpus_path.name),
            "index_fingerprint": self._settings.index_fingerprint,
            "embedding_model": r.embedding_model,
            "embedding_backend": r.embedding_backend,
            "hybrid_enabled": r.hybrid_enabled,
            "dense_candidates": r.dense_candidates,
            "lexical_candidates": r.lexical_candidates,
            "rrf_k": r.rrf_k,
            "rerank_enabled": r.rerank_enabled,
            "rerank_candidates": r.rerank_candidates,
            "mmr_lambda": r.mmr_lambda,
            "max_chunks_per_job": r.max_chunks_per_job,
            "chunk_size": c.chunk_size,
            "chunk_overlap": c.chunk_overlap,
            "measure_k": self._measure_k,
        }


def compare_runs(
    baseline: AggregateMetrics, candidate: AggregateMetrics, *, k: int = 5
) -> dict[str, Any]:
    """Delta between two retrieval variants.

    Absolute deltas rather than percentages: on a 23-query set with metrics
    already in [0, 1], a "40% improvement" from 0.05 to 0.07 is noise dressed as
    a result.
    """
    return {
        f"recall@{k}": round(
            candidate.mean_recall.get(k, 0) - baseline.mean_recall.get(k, 0), 4
        ),
        f"precision@{k}": round(
            candidate.mean_precision.get(k, 0) - baseline.mean_precision.get(k, 0), 4
        ),
        f"ndcg@{k}": round(
            candidate.mean_ndcg.get(k, 0) - baseline.mean_ndcg.get(k, 0), 4
        ),
        "mrr": round(candidate.mrr - baseline.mrr, 4),
        "map": round(candidate.map_score - baseline.map_score, 4),
        "p95_latency_ms": round(candidate.p95_latency_ms - baseline.p95_latency_ms, 1),
    }


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #
class AnswerRunner:
    """End-to-end answer evaluation.

    Runs each case through the real `AnswerTurn` -- the same path a user
    request takes -- so the numbers describe the system, not a test harness
    approximation of it.

    Two accounting rules, both of which exist because breaking them produces a
    number that is wrong in the flattering direction:

    **Every requested case is in the denominator.** A case that raised is an
    outcome, not an absence. Averaging over the cases that produced a report
    means an exception *raises* the reported pass rate, and a run that fell over
    halfway through reports a better mean latency than one that finished.

    **Every model call the run paid for is in the total.** A judged case makes
    three: profile extraction, the turn, and the judge. The turn is the cheapest
    of them.
    """

    def __init__(
        self,
        *,
        answer_turn: Any,
        profile_service: Any,
        settings: Settings,
        judge: Any | None = None,
    ) -> None:
        self._answer_turn = answer_turn
        self._profiles = profile_service
        self._settings = settings
        self._judge = judge

    async def run(self, cases: list[AnswerCase]) -> RunResult:
        started = time.perf_counter()
        started_at = datetime.now(UTC).isoformat()

        reports: list[DeterministicReport] = []
        rows: list[dict[str, Any]] = []
        judgements: list[Any] = []
        errored_case_ids: list[str] = []
        unjudged_case_ids: list[str] = []
        # Fingerprints of the evidence each case was answered from. A run where
        # every case saw the same postings is measuring one retrieval twelve
        # times, whatever its pass rate says.
        evidence_fingerprints: set[str] = set()

        costs = {"generation": 0.0, "profile_extraction": 0.0, "judge": 0.0}
        wall_clock_ms = 0.0
        generation_latency_ms = 0.0
        judge_latency_ms = 0.0

        for index, case in enumerate(cases):
            case_started = time.perf_counter()
            session_id = f"eval_{case.case_id}"
            # Owned here rather than inside the service so that what extraction
            # spent is readable afterwards, including when the turn then fails.
            extraction_budget = RequestBudget(
                max_tokens=self._settings.llm.request_token_budget,
                max_cost_usd=self._settings.llm.request_cost_budget_usd,
            )

            try:
                if case.resume:
                    profile = await self._profiles.extract_or_none(
                        case.resume, budget=extraction_budget
                    )
                    if profile is not None:
                        conversation = self._answer_turn._sessions.get_or_create(
                            session_id
                        )
                        conversation.profile = profile

                turn = await self._answer_turn.execute(
                    message=case.query,
                    session_id=session_id,
                    request_id=f"eval-{index}",
                )
            except Exception as exc:
                # An exception is a legitimate evaluation outcome and must be
                # recorded, not allowed to abort the run and lose every result
                # before it -- and not dropped from the denominators either.
                elapsed_ms = (time.perf_counter() - case_started) * 1000.0
                wall_clock_ms += elapsed_ms
                costs["profile_extraction"] += extraction_budget.cost_usd
                errored_case_ids.append(case.case_id)
                if self._judge is not None:
                    unjudged_case_ids.append(case.case_id)
                log.warning(
                    "eval.case_failed",
                    case_id=case.case_id,
                    error_type=type(exc).__name__,
                )
                rows.append(
                    {
                        "case_id": case.case_id,
                        "status": "errored",
                        "passed": False,
                        "category": case.category,
                        "query": case.query,
                        "error": f"{type(exc).__name__}: {exc}",
                        "judged": False,
                        "cost_usd": round(extraction_budget.cost_usd, 6),
                        "latency_ms": round(elapsed_ms, 1),
                    }
                )
                continue

            costs["profile_extraction"] += extraction_budget.cost_usd
            costs["generation"] += turn.cost_usd
            generation_latency_ms += turn.latency_ms

            answer = _as_grounded_answer(turn)
            report = evaluate_deterministic(
                case,
                answer,
                retrieved_job_ids=set(turn.retrieved_job_ids),
                grounded=turn.grounded,
                strategy=str(turn.strategy),
                tool_calls=turn.tool_calls,
            )
            reports.append(report)

            row: dict[str, Any] = {
                **report.as_row(),
                "status": "passed" if report.passed else "failed",
                "category": case.category,
                "query": case.query,
                "strategy": str(turn.strategy),
                "grounded": turn.grounded,
                "degraded": turn.degraded,
                "citations": len(turn.citations),
                "tools_used": list(turn.tools_used),
                "generation_cost_usd": round(turn.cost_usd, 6),
                "generation_latency_ms": round(turn.latency_ms, 1),
                "evidence_chars": len(turn.context_text),
                "answer_preview": turn.answer[:280],
            }
            evidence_fingerprints.add(
                hashlib.sha256(turn.context_text.encode("utf-8")).hexdigest()[:16]
            )

            if self._judge is not None:
                outcome = await self._judge.judge(case, turn)
                costs["judge"] += outcome.cost_usd
                judge_latency_ms += outcome.latency_ms
                row["judge"] = outcome.as_row()
                row["judged"] = outcome.scored
                if outcome.scored:
                    judgements.append(outcome.judgement)
                else:
                    unjudged_case_ids.append(case.case_id)
            else:
                row["judged"] = False

            elapsed_ms = (time.perf_counter() - case_started) * 1000.0
            wall_clock_ms += elapsed_ms
            row["latency_ms"] = round(elapsed_ms, 1)
            row["cost_usd"] = round(
                turn.cost_usd
                + extraction_budget.cost_usd
                + (row["judge"]["cost_usd"] if "judge" in row else 0.0),
                6,
            )
            rows.append(row)

        duration = time.perf_counter() - started
        summary = self._summarise(
            cases=cases,
            reports=reports,
            judgements=judgements,
            errored_case_ids=errored_case_ids,
            unjudged_case_ids=unjudged_case_ids,
            distinct_evidence_sets=len(evidence_fingerprints),
            costs=costs,
            wall_clock_ms=wall_clock_ms,
            generation_latency_ms=generation_latency_ms,
            judge_latency_ms=judge_latency_ms,
        )

        result = RunResult(
            run_id=_run_id(),
            kind="answers",
            started_at=started_at,
            duration_s=duration,
            config={
                "careerlens_version": __version__,
                "provider": self._settings.llm.provider,
                "roles": self._settings.llm.roles,
                "temperature": self._settings.llm.temperature,
                "index_fingerprint": self._settings.index_fingerprint,
                "top_k_jobs": self._settings.retrieval.top_k_jobs,
                "judge_enabled": self._judge is not None,
            },
            summary=summary,
            per_case=rows,
            # Carried whenever the judge ran, not only when it produced scores:
            # a run whose judgements all failed still needs them to explain what
            # the missing numbers would have meant.
            limitations=list(JUDGE_LIMITATIONS) if self._judge is not None else [],
        )
        log.info(
            "eval.answers_complete",
            **{k: v for k, v in summary.items() if not isinstance(v, dict | list)},
        )
        return result

    # ------------------------------------------------------------------ #
    def _summarise(
        self,
        *,
        cases: list[AnswerCase],
        reports: list[DeterministicReport],
        judgements: list[Any],
        errored_case_ids: list[str],
        unjudged_case_ids: list[str],
        distinct_evidence_sets: int,
        costs: dict[str, float],
        wall_clock_ms: float,
        generation_latency_ms: float,
        judge_latency_ms: float,
    ) -> dict[str, Any]:
        """Turn the per-case record into numbers, denominators declared.

        Every rate here names what it was divided by, because the denominator is
        where an evaluation harness lies to you without anything failing.
        """
        requested = len(cases)
        completed = len(reports)
        passed = sum(1 for report in reports if report.passed)
        failed = completed - passed
        errored = len(errored_case_ids)

        incomplete: list[str] = []
        if errored:
            incomplete.append(f"{errored} case{'s' if errored != 1 else ''} errored")
        if unjudged_case_ids:
            missing = len(unjudged_case_ids)
            incomplete.append(
                f"{missing} requested judgement{'s' if missing != 1 else ''} missing"
            )

        total_cost = sum(costs.values())
        summary: dict[str, Any] = {
            "cases_requested": requested,
            "cases_completed": completed,
            "status_counts": {
                "passed": passed,
                "failed": failed,
                "errored": errored,
            },
            "accounted_for": passed + failed + errored,
            "complete": not incomplete,
            "incomplete_reasons": incomplete,
            "errored_case_ids": errored_case_ids,
            "deterministic_pass_rate": round(
                pass_rate(reports, denominator=requested), 4
            ),
            "ungrounded_citation_rate": round(hallucination_rate(reports), 4),
            # Diagnostic, not a gate: a run in which every case was answered
            # from identical evidence has exercised one retrieval N times, and
            # its pass rate says less than the number of cases suggests.
            "distinct_evidence_sets": distinct_evidence_sets,
            "total_cost_usd": round(total_cost, 6),
            "mean_cost_per_case_usd": (
                round(total_cost / requested, 6) if requested else 0.0
            ),
            "mean_latency_ms": (
                round(wall_clock_ms / requested, 1) if requested else 0.0
            ),
            "cost_usd": {
                "generation": round(costs["generation"], 6),
                "profile_extraction": round(costs["profile_extraction"], 6),
                "judge": round(costs["judge"], 6),
                "total": round(total_cost, 6),
                # A turn that raised may have spent before it raised, and that
                # spend is not visible from here. Say so rather than presenting
                # the total as complete.
                "fully_attributed": errored == 0,
            },
            "latency_ms": {
                "total_wall_clock": round(wall_clock_ms, 1),
                "measured_cases": requested,
                "generation_total": round(generation_latency_ms, 1),
                "judge_total": round(judge_latency_ms, 1),
            },
            "denominators": {
                "deterministic_pass_rate": "cases_requested",
                "ungrounded_citation_rate": "cases_completed",
                "mean_cost_per_case_usd": "cases_requested",
                "mean_latency_ms": "cases_requested",
                "judge_means": "cases_scored",
            },
        }

        if self._judge is not None:
            judge_summary: dict[str, Any] = {
                "requested": requested,
                "scored": len(judgements),
                "missing": len(unjudged_case_ids),
                "unjudged_case_ids": unjudged_case_ids,
                "denominator": "cases_scored",
                "judge_model": self._settings.model_for_role(
                    self._settings.evaluation.judge_role
                ).model,
                "judge_prompt_version": get_registry().get("judge_answer").version,
            }
            if judgements:
                count = len(judgements)
                for dimension in (
                    "groundedness",
                    "correctness",
                    "relevance",
                    "completeness",
                ):
                    judge_summary[f"mean_{dimension}"] = round(
                        sum(getattr(j, dimension) for j in judgements) / count, 3
                    )
                judge_summary["mean_unsupported_claims"] = round(
                    sum(len(j.unsupported_claims) for j in judgements) / count, 3
                )
            summary["judge"] = judge_summary

        return summary


def answer_run_failures(summary: Mapping[str, Any], *, gate: bool) -> list[str]:
    """Every reason an answer run must exit non-zero.

    Two categories, deliberately kept apart, because conflating them is how a
    harness ends up either ignoring its own breakage or refusing to run at all:

    **Harness health.** A case that errored, or a judgement that was requested
    and never produced. These always fail. The run did not measure what it was
    asked to measure, and a partial result reported as a whole one is worse than
    no result -- this is true whether or not a gate was requested.

    **Quality.** Deterministic checks the answers failed, and any ungrounded
    citation. These fail only under `--gate`, so that an exploratory run against
    the fake provider -- which cannot reason and is *expected* to fail the cases
    that need judgement about content -- still reports its number and exits 0.

    Returns the reasons, in that order. Empty means exit 0.
    """
    failures = [str(reason) for reason in summary.get("incomplete_reasons", ())]
    if not gate:
        return failures

    counts = summary.get("status_counts", {})
    failed = int(counts.get("failed", 0))
    if failed:
        rate = summary.get("deterministic_pass_rate", 0.0)
        failures.append(
            f"{failed} case(s) failed a deterministic check "
            f"(pass rate {float(rate):.1%})"
        )

    ungrounded = float(summary.get("ungrounded_citation_rate", 0.0))
    if ungrounded > 0.0:
        failures.append(f"ungrounded citations in {ungrounded:.1%} of answers")

    return failures


def _as_grounded_answer(turn: Any) -> Any:
    """Rebuild a `GroundedAnswer` from a `TurnResult` for the checkers."""
    from careerlens.llm.schemas.answer import GroundedAnswer, JobRecommendation

    return GroundedAnswer(
        answer=turn.answer,
        recommendations=[
            JobRecommendation(
                job_id=rec["job_id"],
                why_it_fits=rec.get("why_it_fits", ""),
                concerns=rec.get("concerns", ""),
            )
            for rec in turn.recommendations
        ],
        followup_question=turn.followup_question,
        insufficient_context=turn.insufficient_context,
    )
