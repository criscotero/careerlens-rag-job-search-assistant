"""The contract `AnswerRunner` owes a reader of its numbers.

Every headline figure this project publishes about answer quality comes out of
`AnswerRunner.run`. A bug here does not fail anything -- it produces a plausible
number that flatters the system, which is the worst failure mode an evaluation
harness has.

Three properties are pinned here, each of which was violated:

* **Every requested case is accounted for.** A case that crashed is a result,
  not an absence. Dropping it from the denominator lets a crash *raise* the
  reported pass rate.
* **Reported cost is total cost.** Profile extraction and judging are model
  calls the run paid for; omitting them understates the price of a run by
  whatever the resume and the judge cost, which is most of it.
* **A judgement that never happened is visible.** Averaging only the
  judgements that succeeded is survivor bias, and it biases *upwards* because
  the answers that break a judge are the unusual ones.

The runner is driven here through stubs rather than a real turn: these are
assertions about accounting arithmetic, and a real provider in the loop would
only make the arithmetic harder to see.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from careerlens.application.use_cases.answer_turn import TurnResult
from careerlens.evaluation.datasets import AnswerCase
from careerlens.evaluation.judge import JudgeOutcome
from careerlens.evaluation.runners import AnswerRunner, answer_run_failures
from careerlens.llm.schemas.judgement import AnswerJudgement
from careerlens.llm.schemas.profile import ResumeProfile

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# Doubles
# --------------------------------------------------------------------------- #
class _Sessions:
    """Just enough of `ConversationStore` for the runner to attach a profile."""

    def __init__(self) -> None:
        self._conversations: dict[str, Any] = {}

    def get_or_create(self, session_id: str) -> Any:
        if session_id not in self._conversations:
            self._conversations[session_id] = SimpleNamespace(
                session_id=session_id, profile=None
            )
        return self._conversations[session_id]


class _AnswerTurnStub:
    """Returns a scripted `TurnResult` per case, or raises what it was given."""

    def __init__(self, outcomes: dict[str, TurnResult | Exception]) -> None:
        self._outcomes = outcomes
        self._sessions = _Sessions()
        self.executed: list[str] = []

    async def execute(
        self, *, message: str, session_id: str, request_id: str
    ) -> TurnResult:
        case_id = session_id.removeprefix("eval_")
        self.executed.append(case_id)
        outcome = self._outcomes[case_id]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _ProfileServiceStub:
    """Charges the budget it is handed, exactly as the real extraction does."""

    def __init__(self, *, cost_usd: float = 0.0, tokens: int = 0) -> None:
        self._cost = cost_usd
        self._tokens = tokens
        self.calls = 0

    async def extract_or_none(self, resume_text: str, *, budget: Any) -> ResumeProfile:
        self.calls += 1
        budget.charge(tokens=self._tokens, cost_usd=self._cost)
        return ResumeProfile(headline="Stub candidate", skills=["python"])


class _JudgeStub:
    """Returns a scripted `JudgeOutcome` per case."""

    def __init__(self, outcomes: dict[str, JudgeOutcome]) -> None:
        self._outcomes = outcomes
        self.judged: list[str] = []

    async def judge(self, case: AnswerCase, turn: TurnResult) -> JudgeOutcome:
        self.judged.append(case.case_id)
        return self._outcomes[case.case_id]


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def _case(case_id: str, **overrides: Any) -> AnswerCase:
    defaults: dict[str, Any] = {
        "case_id": case_id,
        "query": "find me a job",
        "expected_behavior": "recommend something grounded",
    }
    return AnswerCase(**{**defaults, **overrides})


def _turn(*, job_ids: tuple[str, ...] = ("job-1",), **overrides: Any) -> TurnResult:
    defaults: dict[str, Any] = {
        "answer": "Here is a grounded recommendation.",
        "retrieved_job_ids": job_ids,
        "recommendations": [
            {"job_id": job_id, "why_it_fits": "fits", "concerns": ""}
            for job_id in job_ids
        ],
        "grounded": True,
        "cost_usd": 0.0,
        "latency_ms": 100.0,
    }
    return TurnResult(**{**defaults, **overrides})


def _judgement(score: int = 5) -> AnswerJudgement:
    return AnswerJudgement(
        groundedness=score, correctness=score, relevance=score, completeness=score
    )


def _runner(
    settings: Any,
    outcomes: dict[str, TurnResult | Exception],
    *,
    profiles: _ProfileServiceStub | None = None,
    judge: _JudgeStub | None = None,
) -> tuple[AnswerRunner, _AnswerTurnStub]:
    answer_turn = _AnswerTurnStub(outcomes)
    runner = AnswerRunner(
        answer_turn=answer_turn,
        profile_service=profiles or _ProfileServiceStub(),
        settings=settings,
        judge=judge,
    )
    return runner, answer_turn


# --------------------------------------------------------------------------- #
# Accounting for every requested case
# --------------------------------------------------------------------------- #
class TestCaseAccounting:
    async def test_a_crashed_case_cannot_raise_the_pass_rate(self, settings) -> None:  # type: ignore[no-untyped-def]
        """The defect, stated directly.

        One case passes and one crashes. Averaging over only the cases that
        produced a report reports 100%, so an exception *improves* the headline
        number. The denominator must be what was asked for.
        """
        cases = [_case("a1"), _case("a2")]
        runner, _ = _runner(
            settings,
            {"a1": _turn(), "a2": RuntimeError("provider exploded")},
        )

        result = await runner.run(cases)

        assert result.summary["deterministic_pass_rate"] == pytest.approx(0.5)
        assert result.summary["denominators"]["deterministic_pass_rate"] == (
            "cases_requested"
        )

    async def test_every_case_gets_exactly_one_terminal_status(self, settings) -> None:  # type: ignore[no-untyped-def]
        cases = [_case("a1"), _case("a2", must_contain=["nonexistent"]), _case("a3")]
        runner, _ = _runner(
            settings,
            {
                "a1": _turn(),
                "a2": _turn(),
                "a3": ValueError("boom"),
            },
        )

        result = await runner.run(cases)

        statuses = {row["case_id"]: row["status"] for row in result.per_case}
        assert statuses == {"a1": "passed", "a2": "failed", "a3": "errored"}
        counts = result.summary["status_counts"]
        assert counts == {"passed": 1, "failed": 1, "errored": 1}
        assert result.summary["accounted_for"] == result.summary["cases_requested"] == 3

    async def test_an_errored_run_is_marked_incomplete(self, settings) -> None:  # type: ignore[no-untyped-def]
        runner, _ = _runner(settings, {"a1": RuntimeError("nope")})

        result = await runner.run([_case("a1")])

        assert result.summary["complete"] is False
        assert result.summary["incomplete_reasons"] == ["1 case errored"]

    async def test_a_clean_run_is_marked_complete(self, settings) -> None:  # type: ignore[no-untyped-def]
        runner, _ = _runner(settings, {"a1": _turn()})

        result = await runner.run([_case("a1")])

        assert result.summary["complete"] is True
        assert result.summary["incomplete_reasons"] == []

    async def test_identical_evidence_across_cases_is_reported(self, settings) -> None:  # type: ignore[no-untyped-def]
        """A pass rate over N cases answered from one retrieval is a pass rate
        over one case, reported N times. The count makes that visible."""
        same = "job_id: job-1\ntitle: Engineer\nexcerpt: ..."
        runner, _ = _runner(
            settings,
            {"a1": _turn(context_text=same), "a2": _turn(context_text=same)},
        )

        result = await runner.run([_case("a1"), _case("a2")])

        assert result.summary["distinct_evidence_sets"] == 1

    async def test_differing_evidence_is_reported(self, settings) -> None:  # type: ignore[no-untyped-def]
        runner, _ = _runner(
            settings,
            {
                "a1": _turn(context_text="job_id: job-1"),
                "a2": _turn(context_text="job_id: job-2"),
            },
        )

        result = await runner.run([_case("a1"), _case("a2")])

        assert result.summary["distinct_evidence_sets"] == 2

    async def test_a_crash_is_still_timed_and_counted(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Latency has the same denominator problem as the pass rate.

        A case that crashed took real wall-clock time to crash. Measuring only
        the cases that survived means a run that fails fast reports a better
        mean latency than one that succeeds slowly.
        """
        runner, _ = _runner(
            settings, {"a1": _turn(latency_ms=100.0), "a2": RuntimeError("boom")}
        )

        result = await runner.run([_case("a1"), _case("a2")])

        errored = next(row for row in result.per_case if row["case_id"] == "a2")
        assert isinstance(errored["latency_ms"], float)

        measured = sum(row["latency_ms"] for row in result.per_case)
        assert result.summary["latency_ms"]["measured_cases"] == 2
        assert result.summary["latency_ms"]["total_wall_clock"] == pytest.approx(
            measured, abs=0.2
        )
        assert result.summary["mean_latency_ms"] == pytest.approx(measured / 2, abs=0.2)
        assert result.summary["denominators"]["mean_latency_ms"] == "cases_requested"


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #
class TestCostAttribution:
    async def test_total_cost_includes_extraction_and_judging(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Generation is the cheapest of the three calls a judged case makes.

        Reporting only the turn's own spend understated a judged run by the
        resume extraction (the largest input in the system) plus the judge (the
        most expensive model in the config).
        """
        profiles = _ProfileServiceStub(cost_usd=0.002, tokens=1_500)
        judge = _JudgeStub(
            {"a1": JudgeOutcome(case_id="a1", judgement=_judgement(), cost_usd=0.005)}
        )
        runner, _ = _runner(
            settings,
            {"a1": _turn(cost_usd=0.01)},
            profiles=profiles,
            judge=judge,
        )

        result = await runner.run([_case("a1", resume="Some resume text")])

        cost = result.summary["cost_usd"]
        assert cost["generation"] == pytest.approx(0.01)
        assert cost["profile_extraction"] == pytest.approx(0.002)
        assert cost["judge"] == pytest.approx(0.005)
        assert cost["total"] == pytest.approx(0.017)
        assert result.summary["total_cost_usd"] == pytest.approx(0.017)

    async def test_mean_cost_is_per_requested_case(self, settings) -> None:  # type: ignore[no-untyped-def]
        runner, _ = _runner(
            settings, {"a1": _turn(cost_usd=0.01), "a2": RuntimeError("boom")}
        )

        result = await runner.run([_case("a1"), _case("a2")])

        assert result.summary["mean_cost_per_case_usd"] == pytest.approx(0.005)

    async def test_unattributed_spend_on_a_crash_is_declared(self, settings) -> None:  # type: ignore[no-untyped-def]
        """A turn that raised may still have spent money before it raised.

        The runner cannot see that spend, so the honest move is to say the
        total is a lower bound rather than to present it as complete.
        """
        runner, _ = _runner(settings, {"a1": _turn(), "a2": RuntimeError("boom")})

        result = await runner.run([_case("a1"), _case("a2")])

        assert result.summary["cost_usd"]["fully_attributed"] is False


# --------------------------------------------------------------------------- #
# Judging
# --------------------------------------------------------------------------- #
class TestJudgeAccounting:
    async def test_a_failed_judgement_is_reported_not_dropped(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Survivor bias, stated directly.

        The judge scores one answer 5 and fails on the other. Averaging the
        survivors reports a flawless 5.0 and never mentions that half the set
        was not scored.
        """
        judge = _JudgeStub(
            {
                "a1": JudgeOutcome(case_id="a1", judgement=_judgement(5)),
                "a2": JudgeOutcome(case_id="a2", error="StructuredOutputError"),
            }
        )
        runner, _ = _runner(settings, {"a1": _turn(), "a2": _turn()}, judge=judge)

        result = await runner.run([_case("a1"), _case("a2")])

        judge_summary = result.summary["judge"]
        assert judge_summary["requested"] == 2
        assert judge_summary["scored"] == 1
        assert judge_summary["missing"] == 1
        assert judge_summary["unjudged_case_ids"] == ["a2"]
        assert judge_summary["denominator"] == "cases_scored"
        assert result.summary["complete"] is False
        assert "1 requested judgement missing" in result.summary["incomplete_reasons"]

    async def test_a_fully_judged_run_is_complete(self, settings) -> None:  # type: ignore[no-untyped-def]
        judge = _JudgeStub({"a1": JudgeOutcome(case_id="a1", judgement=_judgement(4))})
        runner, _ = _runner(settings, {"a1": _turn()}, judge=judge)

        result = await runner.run([_case("a1")])

        assert result.summary["judge"]["missing"] == 0
        assert result.summary["judge"]["mean_groundedness"] == pytest.approx(4.0)
        assert result.summary["complete"] is True

    async def test_an_errored_case_is_never_silently_judged(self, settings) -> None:  # type: ignore[no-untyped-def]
        """A case that produced no answer cannot be scored, and that is a
        missing judgement rather than a judgement that did not need to happen."""
        judge = _JudgeStub({"a1": JudgeOutcome(case_id="a1", judgement=_judgement())})
        runner, _ = _runner(
            settings, {"a1": _turn(), "a2": RuntimeError("boom")}, judge=judge
        )

        result = await runner.run([_case("a1"), _case("a2")])

        assert result.summary["judge"]["requested"] == 2
        assert result.summary["judge"]["unjudged_case_ids"] == ["a2"]

    async def test_judge_limitations_ship_with_a_judged_run(self, settings) -> None:  # type: ignore[no-untyped-def]
        judge = _JudgeStub({"a1": JudgeOutcome(case_id="a1", judgement=_judgement())})
        runner, _ = _runner(settings, {"a1": _turn()}, judge=judge)

        result = await runner.run([_case("a1")])

        assert result.limitations

    async def test_limitations_ship_even_when_every_judgement_failed(
        self, settings
    ) -> None:  # type: ignore[no-untyped-def]
        """The missing numbers still need explaining."""
        judge = _JudgeStub({"a1": JudgeOutcome(case_id="a1", error="LLMError")})
        runner, _ = _runner(settings, {"a1": _turn()}, judge=judge)

        result = await runner.run([_case("a1")])

        assert result.limitations
        assert "mean_groundedness" not in result.summary["judge"]


# --------------------------------------------------------------------------- #
# What makes a run exit non-zero
# --------------------------------------------------------------------------- #
class TestGatePolicy:
    """`--gate` is the only thing CI reads. It has to mean what it says.

    Harness health and answer quality are separate categories: an incomplete
    run always fails, because it did not measure what it was asked to; a
    deterministic quality failure fails only when a gate was requested, so an
    exploratory run against the fake provider can report its honest number and
    still exit 0.
    """

    def test_deterministic_failures_fail_the_gate(self) -> None:
        summary = {
            "status_counts": {"passed": 10, "failed": 2, "errored": 0},
            "deterministic_pass_rate": 0.8333,
            "ungrounded_citation_rate": 0.0,
            "incomplete_reasons": [],
        }
        failures = answer_run_failures(summary, gate=True)
        assert len(failures) == 1
        assert "2 case(s) failed a deterministic check" in failures[0]
        assert "83.3%" in failures[0]

    def test_deterministic_failures_do_not_fail_an_ungated_run(self) -> None:
        summary = {
            "status_counts": {"passed": 10, "failed": 2, "errored": 0},
            "deterministic_pass_rate": 0.8333,
            "ungrounded_citation_rate": 0.0,
            "incomplete_reasons": [],
        }
        assert answer_run_failures(summary, gate=False) == []

    def test_an_incomplete_run_fails_without_a_gate(self) -> None:
        summary = {
            "status_counts": {"passed": 11, "failed": 0, "errored": 1},
            "deterministic_pass_rate": 0.9167,
            "ungrounded_citation_rate": 0.0,
            "incomplete_reasons": ["1 case errored"],
        }
        assert answer_run_failures(summary, gate=False) == ["1 case errored"]

    def test_missing_judgements_fail_without_a_gate(self) -> None:
        summary = {
            "status_counts": {"passed": 12, "failed": 0, "errored": 0},
            "deterministic_pass_rate": 1.0,
            "ungrounded_citation_rate": 0.0,
            "incomplete_reasons": ["3 requested judgements missing"],
        }
        assert answer_run_failures(summary, gate=False) == [
            "3 requested judgements missing"
        ]

    def test_ungrounded_citations_fail_the_gate(self) -> None:
        summary = {
            "status_counts": {"passed": 12, "failed": 0, "errored": 0},
            "deterministic_pass_rate": 1.0,
            "ungrounded_citation_rate": 0.0833,
            "incomplete_reasons": [],
        }
        failures = answer_run_failures(summary, gate=True)
        assert failures == ["ungrounded citations in 8.3% of answers"]

    def test_a_clean_gated_run_passes(self) -> None:
        summary = {
            "status_counts": {"passed": 12, "failed": 0, "errored": 0},
            "deterministic_pass_rate": 1.0,
            "ungrounded_citation_rate": 0.0,
            "incomplete_reasons": [],
        }
        assert answer_run_failures(summary, gate=True) == []

    async def test_the_gate_reads_a_real_summary(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Guards the seam: a renamed summary key must not silently open it."""
        runner, _ = _runner(
            settings, {"a1": _turn(), "a2": _turn(), "a3": RuntimeError("boom")}
        )

        result = await runner.run(
            [_case("a1"), _case("a2", must_contain=["absent"]), _case("a3")]
        )

        assert answer_run_failures(result.summary, gate=False) == ["1 case errored"]
        gated = answer_run_failures(result.summary, gate=True)
        assert len(gated) == 2
        assert any("failed a deterministic check" in f for f in gated)
