"""LLM-as-judge.

Used only for the dimensions no deterministic check can cover: correctness,
relevance, completeness. Groundedness is also judged, but only as a cross-check
against the exact citation-grounding computation -- if the two disagree
systematically, the judge is not reliable on this task and the deterministic
number is the one to believe.

The judge is shown **exactly what the generator was shown**: the sanitised
posting block and the profile line, captured on the turn at generation time. Two
things follow from that, and both are the point:

* it cannot penalise the generator for omitting something it never saw, and
* it can catch the hallucination the deterministic layer structurally cannot --
  a fabricated salary, requirement or year-count attached to a posting that
  really was retrieved, where every citation is grounded and the invention is in
  the detail.

Offline only. The judge is never on the request path, which is why it can afford
a stronger and more expensive model than the generator.

Every limitation of this method is enumerated in `evaluators.JUDGE_LIMITATIONS`
and written into every run's output file. A judge score reported without them is
a number pretending to be a measurement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from careerlens.config import Settings
from careerlens.evaluation.datasets import AnswerCase
from careerlens.exceptions import LLMError, StructuredOutputError
from careerlens.llm.client import LLMRequest
from careerlens.llm.prompts import get_registry
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.schemas.judgement import AnswerJudgement
from careerlens.llm.structured_output import generate_structured
from careerlens.observability import get_logger

log = get_logger(__name__)

#: Characters of retrieved context shown to the judge. Sized to hold the whole
#: generator-side context block (`retrieval.context_char_budget`, 9k by default)
#: plus its match analysis, because a truncated posting turns a verifiable claim
#: into an unverifiable one and the judge has no way to tell the difference.
MAX_JUDGE_CONTEXT_CHARS = 12_000

_TRUNCATION_NOTICE = (
    "\n\n[context truncated for the judge: claims about postings below this "
    "point cannot be verified against it]"
)

_NO_PROFILE = "(no candidate profile was extracted for this case)"


@dataclass(frozen=True, slots=True)
class JudgeOutcome:
    """The result of asking the judge about one case -- including a refusal.

    Returned instead of `AnswerJudgement | None` so that a judgement that never
    happened is a value a caller has to handle rather than an absence it can
    average over without noticing. Averaging only the scores that came back is
    survivor bias, and it biases upwards: the answers that break a judge are the
    unusual ones.
    """

    case_id: str
    judgement: AnswerJudgement | None = None
    #: Empty when scored; otherwise why the judgement could not be produced.
    error: str = ""
    cost_usd: float = 0.0
    tokens_used: int = 0
    latency_ms: float = 0.0
    #: Size of the evidence the judge was given, so a reader can see when a
    #: score was formed against almost nothing.
    evidence_chars: int = 0

    @property
    def scored(self) -> bool:
        return self.judgement is not None

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "scored": self.scored,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 1),
            "evidence_chars": self.evidence_chars,
        }
        if self.judgement is not None:
            row.update(self.judgement.as_row())
        else:
            row["error"] = self.error
        return row


class AnswerJudge:
    """Scores one answer against its context and the case's expectations."""

    def __init__(self, *, client: Any, settings: Settings) -> None:
        self._client = client
        self._settings = settings
        self._prompts = get_registry()
        self._role = settings.evaluation.judge_role

    async def judge(self, case: AnswerCase, turn: Any) -> JudgeOutcome:
        """Score a turn, or report why it could not be scored.

        Never raises: a judge failure should cost one score, not the whole
        evaluation run. It also never returns nothing -- the failure is carried
        back, with what it spent, so the caller can report it.
        """
        started = time.perf_counter()
        context = _render_context(turn)
        prompt = self._prompts.render(
            "judge_answer",
            question=case.query,
            expected_behavior=case.expected_behavior or "(not specified)",
            candidate_profile=_render_profile(turn),
            context=context,
            answer=turn.answer,
        )
        request = LLMRequest(
            messages=prompt.messages,
            role=self._role,
            temperature=0.0,
            max_output_tokens=prompt.max_output_tokens,
            prompt_name=prompt.name,
            prompt_version=prompt.version,
        )

        budget = RequestBudget(max_tokens=30_000, max_cost_usd=0.20, max_calls=3)
        try:
            judgement, _ = await generate_structured(
                self._client, request, AnswerJudgement, budget=budget
            )
        except (LLMError, StructuredOutputError) as exc:
            log.warning(
                "judge.failed",
                case_id=case.case_id,
                error_code=getattr(exc, "error_code", "unknown"),
            )
            return JudgeOutcome(
                case_id=case.case_id,
                error=(
                    f"{type(exc).__name__}: {getattr(exc, 'error_code', 'unknown')}"
                ),
                # The call still spent whatever it spent before failing.
                cost_usd=budget.cost_usd,
                tokens_used=budget.tokens_used,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                evidence_chars=len(context),
            )

        return JudgeOutcome(
            case_id=case.case_id,
            judgement=judgement,
            cost_usd=budget.cost_usd,
            tokens_used=budget.tokens_used,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            evidence_chars=len(context),
        )


def _render_context(turn: Any) -> str:
    """The evidence the judge scores against.

    The posting block captured on the turn, verbatim. Not a re-retrieval, which
    would score the answer against context the generator never had, and not an
    index of ids and titles, which cannot separate a requirement copied out of a
    posting from one invented about it.
    """
    captured = str(getattr(turn, "context_text", "") or "").strip()
    if captured:
        if len(captured) > MAX_JUDGE_CONTEXT_CHARS:
            return captured[:MAX_JUDGE_CONTEXT_CHARS] + _TRUNCATION_NOTICE
        return captured

    # No context was captured. Say so plainly rather than substituting a
    # thinner rendering that reads like evidence.
    if not turn.citations and not turn.retrieved_job_ids:
        return "(no job postings were retrieved for this query)"

    known = sorted({c.job_id for c in turn.citations} | set(turn.retrieved_job_ids))
    return (
        "(the posting text shown to the generator was not captured for this "
        "turn, so claims about these postings cannot be verified against it; "
        "only their identifiers are known)\n"
        + "\n".join(f"job_id: {job_id}" for job_id in known[:20])
    )


def _render_profile(turn: Any) -> str:
    """The candidate line the generator was given.

    Fit is one of the four scored dimensions. Scoring it without the candidate
    is scoring something else and reporting it under the same name.
    """
    return str(getattr(turn, "profile_summary", "") or "").strip() or _NO_PROFILE
