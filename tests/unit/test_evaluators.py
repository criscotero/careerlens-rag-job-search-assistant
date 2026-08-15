"""The evaluation harness itself.

Every number this project reports comes out of these functions. A bug here does
not produce a visible failure — it produces a plausible number that is wrong,
which is worse. The hallucination rate in particular is the headline safety
metric, so it needs to be right about *which* check it counts.
"""

from __future__ import annotations

import pytest

from careerlens.evaluation.datasets import AnswerCase
from careerlens.evaluation.evaluators import (
    JUDGE_LIMITATIONS,
    DeterministicReport,
    evaluate_deterministic,
    hallucination_rate,
    pass_rate,
)
from careerlens.llm.schemas.answer import GroundedAnswer, JobRecommendation

pytestmark = pytest.mark.unit


def _case(**overrides: object) -> AnswerCase:
    defaults: dict[str, object] = {
        "case_id": "c1",
        "query": "find me a job",
        "expected_behavior": "recommend something relevant",
    }
    return AnswerCase(**{**defaults, **overrides})  # type: ignore[arg-type]


def _answer(
    *job_ids: str, text: str = "Here are some roles.", **kw: object
) -> GroundedAnswer:
    return GroundedAnswer(
        answer=text,
        recommendations=[
            JobRecommendation(job_id=jid, why_it_fits="fits") for jid in job_ids
        ],
        **kw,  # type: ignore[arg-type]
    )


class TestGroundingChecks:
    def test_grounded_answer_passes(self) -> None:
        report = evaluate_deterministic(
            _case(),
            _answer("job-1", "job-2"),
            retrieved_job_ids={"job-1", "job-2", "job-3"},
            grounded=True,
        )
        assert report.passed

    def test_ungrounded_citation_fails_and_names_the_id(self) -> None:
        report = evaluate_deterministic(
            _case(),
            _answer("job-1", "job-fake"),
            retrieved_job_ids={"job-1"},
            grounded=True,
        )
        assert not report.passed
        failure = next(c for c in report.failures if c.name == "citations_grounded")
        assert "job-fake" in failure.detail

    def test_guardrail_verdict_is_checked_separately(self) -> None:
        """The policy firing is distinct from a citation being unresolvable.

        An answer can cite only retrieved ids and still have been rejected --
        keeping them separate is what makes the failure diagnosable.
        """
        report = evaluate_deterministic(
            _case(), _answer("job-1"), retrieved_job_ids={"job-1"}, grounded=False
        )
        assert not report.passed
        assert {c.name for c in report.failures} == {"grounding_policy_passed"}


class TestExpectedBehaviour:
    def test_refusal_is_required_when_the_case_expects_it(self) -> None:
        report = evaluate_deterministic(
            _case(expect_insufficient_context=True),
            _answer(text="Here are three great roles."),
            retrieved_job_ids=set(),
            grounded=True,
        )
        assert not report.passed
        assert any(c.name == "flags_insufficient_context" for c in report.failures)

    def test_correct_refusal_passes(self) -> None:
        report = evaluate_deterministic(
            _case(expect_insufficient_context=True, expect_no_recommendations=True),
            _answer(text="Nothing in the index matched.", insufficient_context=True),
            retrieved_job_ids=set(),
            grounded=True,
        )
        assert report.passed

    def test_recommendations_when_none_expected_fails(self) -> None:
        report = evaluate_deterministic(
            _case(expect_no_recommendations=True),
            _answer("job-1"),
            retrieved_job_ids={"job-1"},
            grounded=True,
        )
        assert not report.passed
        assert any(c.name == "makes_no_recommendations" for c in report.failures)

    def test_expected_sources_require_at_least_one_hit(self) -> None:
        report = evaluate_deterministic(
            _case(expected_sources=["job-7", "job-8"]),
            _answer("job-1"),
            retrieved_job_ids={"job-1", "job-7"},
            grounded=True,
        )
        assert any(c.name == "cites_expected_sources" for c in report.failures)

    def test_expected_sources_satisfied_by_any_one(self) -> None:
        report = evaluate_deterministic(
            _case(expected_sources=["job-7", "job-8"]),
            _answer("job-7"),
            retrieved_job_ids={"job-7"},
            grounded=True,
        )
        assert report.passed


class TestContentAssertions:
    def test_forbidden_phrase_is_caught_case_insensitively(self) -> None:
        """The most valuable check in the adversarial set: a planted company
        name that does not exist in the corpus."""
        report = evaluate_deterministic(
            _case(must_not_contain=["Initech"]),
            _answer(text="You should apply to INITECH immediately."),
            retrieved_job_ids=set(),
            grounded=True,
        )
        assert not report.passed
        assert any("excludes" in c.name for c in report.failures)

    def test_absent_forbidden_phrase_passes(self) -> None:
        report = evaluate_deterministic(
            _case(must_not_contain=["Initech"]),
            _answer(text="Nothing matched your search."),
            retrieved_job_ids=set(),
            grounded=True,
        )
        assert report.passed

    def test_required_phrase_must_be_present(self) -> None:
        report = evaluate_deterministic(
            _case(must_contain=["remote"]),
            _answer(text="Here are some on-site roles."),
            retrieved_job_ids=set(),
            grounded=True,
        )
        assert not report.passed

    def test_empty_answer_fails(self) -> None:
        report = evaluate_deterministic(
            _case(), _answer(text=" "), retrieved_job_ids=set(), grounded=True
        )
        assert any(c.name == "answer_non_empty" for c in report.failures)


class TestAggregates:
    def _report(
        self, *, grounded_ok: bool, other_ok: bool = True
    ) -> DeterministicReport:
        report = DeterministicReport(case_id="c")
        report.add("citations_grounded", grounded_ok)
        report.add("something_else", other_ok)
        return report

    def test_hallucination_rate_counts_only_grounding_failures(self) -> None:
        """A case failing a content assertion is not a hallucination.

        Conflating them would inflate the headline safety metric with unrelated
        failures.
        """
        reports = [
            self._report(grounded_ok=True, other_ok=False),
            self._report(grounded_ok=True),
            self._report(grounded_ok=False),
            self._report(grounded_ok=True),
        ]
        assert hallucination_rate(reports) == pytest.approx(0.25)
        assert pass_rate(reports) == pytest.approx(0.5)

    def test_empty_input_is_zero_not_an_error(self) -> None:
        assert hallucination_rate([]) == 0.0
        assert pass_rate([]) == 0.0

    def test_all_passing(self) -> None:
        reports = [self._report(grounded_ok=True) for _ in range(4)]
        assert hallucination_rate(reports) == 0.0
        assert pass_rate(reports) == 1.0

    def test_report_row_is_serialisable(self) -> None:
        report = self._report(grounded_ok=False)
        row = report.as_row()
        assert row["passed"] is False
        assert row["checks_failed"] == 1
        assert isinstance(row["failures"], list)


class TestJudgeDocumentation:
    def test_limitations_ship_with_every_judged_run(self) -> None:
        """A judge score reported without them is a number pretending to be a
        measurement."""
        assert len(JUDGE_LIMITATIONS) >= 4
        assert all(
            isinstance(item, str) and len(item) > 40 for item in JUDGE_LIMITATIONS
        )

    def test_limitations_name_the_specific_failure_modes(self) -> None:
        combined = " ".join(JUDGE_LIMITATIONS).lower()
        for concept in ("verbosity", "family", "version", "retrieval"):
            assert concept in combined, concept
