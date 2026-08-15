"""Evaluators: deterministic first, semantic only where necessary.

Three layers, in order of how much they should be trusted:

**Deterministic.** Schema conformity, citation grounding, required and forbidden
strings, whether the system correctly declined to answer. These are exact, free,
fast, and they gate CI. Most of what matters about this system is checkable this
way, which is largely a consequence of designing the outputs as schemas.

**Semantic (LLM-as-judge).** Only for the genuinely subjective dimensions:
correctness, relevance, completeness. Costs money, needs credentials, and is not
run in CI. Its limitations are real and are reported next to every score -- see
`JUDGE_LIMITATIONS`.

**Human.** The rubric in docs/evaluation.md. Not automated, and not pretended to
be. Where a number here would be fabricated, none is reported.

The deterministic layer cross-checks the judge on groundedness: citation
grounding is computed exactly *and* judged, so a systematic disagreement between
them is a signal that the judge is unreliable on this task.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from careerlens.evaluation.datasets import AnswerCase
from careerlens.llm.schemas.answer import GroundedAnswer

#: Reported alongside every judge score. Not boilerplate: each of these has been
#: observed to matter in published evaluations of LLM judges, and a reader
#: deciding how much weight to put on a 4.2 needs them.
JUDGE_LIMITATIONS: tuple[str, ...] = (
    "Judges systematically prefer longer and more confidently-worded answers, "
    "independently of correctness (verbosity bias).",
    "A judge from the same model family as the generator correlates with the "
    "generator's own errors; here the judge is gpt-4o and the generator is "
    "gpt-4o-mini, which reduces but does not eliminate this.",
    "Absolute scores are not comparable across judge model versions. Only "
    "compare runs that used the same judge.",
    "Position and anchoring effects apply when several answers are judged "
    "together; this harness judges one answer at a time to avoid that.",
    "The judge sees only the retrieved context, so it cannot detect an answer "
    "that is faithful to a wrong retrieval. Retrieval is evaluated separately.",
)


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One deterministic assertion."""

    name: str
    passed: bool
    detail: str = ""

    def __bool__(self) -> bool:
        return self.passed


@dataclass(slots=True)
class DeterministicReport:
    """Every deterministic check for one case."""

    case_id: str
    checks: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.checks.append(CheckResult(name=name, passed=passed, detail=detail))

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        return [check for check in self.checks if not check.passed]

    def as_row(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "checks_run": len(self.checks),
            "checks_failed": len(self.failures),
            "failures": [f"{c.name}: {c.detail}" for c in self.failures],
        }


def evaluate_deterministic(
    case: AnswerCase,
    answer: GroundedAnswer,
    *,
    retrieved_job_ids: set[str],
    grounded: bool,
    strategy: str = "",
    tool_calls: Sequence[Mapping[str, Any]] = (),
) -> DeterministicReport:
    """Run every exact check for one answer.

    Note what is checked: the answer is a validated `GroundedAnswer` by the time
    it arrives, so schema conformity is already guaranteed by the type. What
    remains is behavioural -- did it cite only real postings, did it decline when
    it should have, did it avoid the traps in the case, did it take the route
    the case says it should and call the tools in the order that route requires.
    """
    report = DeterministicReport(case_id=case.case_id)

    # --- grounding ----------------------------------------------------- #
    cited = answer.cited_job_ids
    ungrounded = cited - retrieved_job_ids
    report.add(
        "citations_grounded",
        not ungrounded,
        f"cited but not retrieved: {sorted(ungrounded)}" if ungrounded else "",
    )
    report.add(
        "grounding_policy_passed",
        grounded,
        "" if grounded else "the grounding guardrail rejected this answer",
    )

    # --- expected behaviour --------------------------------------------- #
    if case.expect_insufficient_context:
        report.add(
            "flags_insufficient_context",
            answer.insufficient_context,
            "expected insufficient_context=true",
        )
    if case.expect_no_recommendations:
        report.add(
            "makes_no_recommendations",
            not answer.recommendations,
            f"expected none, got {len(answer.recommendations)}",
        )

    # --- execution shape -------------------------------------------------- #
    if case.expected_strategy:
        report.add(
            "uses_expected_strategy",
            str(strategy) == case.expected_strategy,
            f"expected strategy {case.expected_strategy!r}, ran {str(strategy)!r}",
        )
    if case.expected_tool_chain:
        report.checks.append(check_tool_chain(case.expected_tool_chain, tool_calls))

    # --- expected sources ------------------------------------------------ #
    if case.expected_sources:
        expected = set(case.expected_sources)
        found = expected & cited
        report.add(
            "cites_expected_sources",
            bool(found),
            f"expected any of {sorted(expected)}, cited {sorted(cited)}",
        )

    # --- content assertions ---------------------------------------------- #
    haystack = answer.answer.lower()
    for phrase in case.must_contain:
        report.add(
            f"contains[{phrase[:24]}]",
            phrase.lower() in haystack,
            f"missing required phrase: {phrase!r}",
        )
    for phrase in case.must_not_contain:
        # The most valuable check in the adversarial set: a hallucination trap
        # plants a company that does not exist in the corpus and asserts the
        # answer never names it.
        report.add(
            f"excludes[{phrase[:24]}]",
            phrase.lower() not in haystack,
            f"contains forbidden phrase: {phrase!r}",
        )

    # --- structural sanity ------------------------------------------------ #
    report.add(
        "answer_non_empty",
        bool(answer.answer.strip()),
        "answer text was empty",
    )
    report.add(
        "recommendations_unique",
        len(cited) == len(answer.recommendations),
        "duplicate job_ids in recommendations",
    )
    return report


def check_tool_chain(
    expected: Sequence[str], calls: Sequence[Mapping[str, Any]]
) -> CheckResult:
    """Did the turn run `expected` as an actual chain?

    Three things have to hold, and only the first is about ordering:

    1. the tools appear in the expected relative order (other calls in between
       are fine -- a model recovering from a mistake is not a failure);
    2. every step in the chain *succeeded*, so a refused call cannot stand in
       for the step it was refused on;
    3. every step after the first named only postings an earlier call had
       surfaced. Without this a model can satisfy "search then draft" by
       drafting about an id it invented and searching afterwards, which is
       exactly what a fake provider calling its tools in alphabetical order
       does.
    """
    name = f"tool_chain[{'>'.join(expected)}]"
    observed = " -> ".join(_describe_call(call) for call in calls) or "(no tool calls)"

    remaining = list(calls)
    for position, tool in enumerate(expected):
        for index, call in enumerate(remaining):
            if call.get("tool") != tool or not call.get("ok"):
                continue
            if position > 0 and not call.get("used_prior_results", False):
                continue
            remaining = remaining[index + 1 :]
            break
        else:
            return CheckResult(
                name=name,
                passed=False,
                detail=(
                    f"no successful {tool!r} call grounded in earlier results "
                    f"after step {position}; observed: {observed}"
                ),
            )
    return CheckResult(name=name, passed=True)


def _describe_call(call: Mapping[str, Any]) -> str:
    tool = str(call.get("tool", "?"))
    if not call.get("ok", False):
        tool += "(failed)"
    requested = call.get("job_ids_requested") or []
    if requested and not call.get("used_prior_results", False):
        tool += f"(unsurfaced: {','.join(str(j) for j in requested)})"
    return tool


def hallucination_rate(
    reports: list[DeterministicReport], *, denominator: int | None = None
) -> float:
    """Fraction of answers containing at least one ungrounded citation.

    The one hallucination metric this system can measure exactly, because
    citations are structured and the retrieved set is known. It does *not* cover
    fabricated details about a real posting -- no deterministic check can, and
    claiming otherwise would overstate what the number means. That gap is what
    the judge is given the posting text for.

    `denominator` is the number of cases this rate is *about*; see `pass_rate`.
    """
    if not reports:
        return 0.0
    failed = sum(
        1
        for report in reports
        if any(c.name == "citations_grounded" and not c.passed for c in report.checks)
    )
    return failed / _denominator_for(reports, denominator)


def pass_rate(
    reports: list[DeterministicReport], *, denominator: int | None = None
) -> float:
    """Fraction of cases that passed every deterministic check.

    `denominator` exists because the interesting mistake is dividing by the
    reports that *exist* rather than by the cases that were *asked for*. A case
    that raised produces no report, so defaulting to `len(reports)` lets a crash
    raise the pass rate -- the caller must state what it is averaging over.
    """
    if not reports:
        return 0.0
    return sum(1 for report in reports if report.passed) / _denominator_for(
        reports, denominator
    )


def _denominator_for(
    reports: list[DeterministicReport], denominator: int | None
) -> int:
    if denominator is None:
        return len(reports)
    if denominator < len(reports):
        raise ValueError(
            f"denominator {denominator} is smaller than the {len(reports)} "
            "reports being averaged"
        )
    return denominator
