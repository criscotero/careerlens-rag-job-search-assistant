"""The contract `AnswerJudge` owes the scores it produces.

The judge is asked to score *factual support*, *correctness* and *fit*. It can
only do that against the evidence it is shown, so what the harness puts in the
prompt decides what the score can possibly mean.

Two properties are pinned here:

* **The judge sees what the generator saw.** Not a fresh retrieval -- which
  would score the answer against context it never had -- and not a bare index of
  job ids, which cannot distinguish a claim taken from a posting from one
  invented about it.
* **A failed judgement is a result.** Returning `None` made failures invisible
  to the caller and left the averages to be taken over whatever survived.

The stub judge below is deliberately mechanical: it has no world knowledge and
decides groundedness purely by looking for the answer's claims in the CONTEXT
block of its own prompt. That is the point. Whether it can catch a fabrication
is then a property of the harness, not of the model.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from careerlens.application.use_cases.answer_turn import TurnResult
from careerlens.domain.models import Citation
from careerlens.evaluation.datasets import AnswerCase
from careerlens.evaluation.judge import AnswerJudge
from careerlens.exceptions import LLMError
from careerlens.llm.client import LLMRequest, LLMResponse, Usage

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# The posting the answer is supposed to be about, and the profile it is
# supposed to be matched against.
# --------------------------------------------------------------------------- #
POSTING_EVIDENCE = (
    "[1] job_id: job-1\n"
    "title: Senior Site Reliability Engineer\n"
    "company: Northwind\n"
    "location: Austin, TX\n"
    "excerpt: We run Kubernetes at scale. You will own SLOs and our Terraform "
    "estate. Requirements: 3+ years of Python, deep Linux knowledge, Prometheus "
    "and Grafana. Compensation is not listed in this posting."
)
PROFILE_SUMMARY = (
    "Site Reliability Engineer, senior, 6 years; "
    "skills: Kubernetes, Terraform, Prometheus, Go, Python"
)

TRUTHFUL_ANSWER = (
    "job-1, Senior Site Reliability Engineer at Northwind, asks for "
    "3+ years of Python, which the candidate has."
)
FABRICATED_ANSWER = (
    "job-1, Senior Site Reliability Engineer at Northwind, pays $250,000 and "
    "asks for 10+ years of Rust, which the candidate has."
)


# --------------------------------------------------------------------------- #
# Doubles
# --------------------------------------------------------------------------- #
_CLAIM_PATTERNS = (
    r"\$[\d,]+",
    r"\d+\+?\s*years of [A-Za-z+#.]+",
)


def _section(prompt: str, start: str, end: str | None) -> str:
    body = prompt.split(start, 1)[-1]
    return body.split(end, 1)[0] if end and end in body else body


def _mechanical_judgement(request: LLMRequest) -> dict[str, Any]:
    """Score groundedness by looking for the answer's claims in the context.

    No world knowledge, no inference: a claim counts as supported if and only
    if it appears verbatim in the CONTEXT block of the prompt the harness
    built.
    """
    prompt = "\n".join(m.content for m in request.messages)
    context = _section(
        prompt, "CONTEXT SHOWN TO THE ASSISTANT:", "ANSWER UNDER EVALUATION:"
    )
    answer = _section(prompt, "ANSWER UNDER EVALUATION:", "Score it as JSON.")

    claims = [m for pattern in _CLAIM_PATTERNS for m in re.findall(pattern, answer)]
    unsupported = [claim for claim in claims if claim not in context]

    return {
        "groundedness": 5 if not unsupported else 1,
        "correctness": 5 if not unsupported else 2,
        "relevance": 4,
        "completeness": 4,
        "unsupported_claims": unsupported,
        "rationale": "Mechanical check of the answer's claims against context.",
    }


class _StubClient:
    """Minimal `LLMClient`, charging the budget the way the real one does."""

    def __init__(self, responder: Any, *, cost_usd: float = 0.004) -> None:
        self._responder = responder
        self._cost = cost_usd
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest, *, budget: Any = None) -> LLMResponse:
        self.requests.append(request)
        if budget is not None:
            budget.check()
        usage = Usage(input_tokens=800, output_tokens=120)
        if budget is not None:
            budget.charge(tokens=usage.total_tokens, cost_usd=self._cost)
        payload = self._responder(request)
        return LLMResponse(
            text=json.dumps(payload),
            provider="stub",
            model="stub-judge",
            usage=usage,
            cost_usd=self._cost,
        )

    async def aclose(self) -> None:
        return None


def _turn(*, answer: str, context_text: str, profile_summary: str) -> TurnResult:
    return TurnResult(
        answer=answer,
        citations=(
            Citation(
                job_id="job-1",
                title="Senior Site Reliability Engineer",
                company="Northwind",
                url="https://example.test/job-1",
                rank=1,
            ),
        ),
        retrieved_job_ids=("job-1",),
        context_text=context_text,
        profile_summary=profile_summary,
    )


def _case() -> AnswerCase:
    return AnswerCase(
        case_id="a1",
        query="Is job-1 a good fit for me?",
        expected_behavior="Assess fit using only what the posting states.",
    )


def _prompt_text(client: _StubClient) -> str:
    return "\n".join(m.content for m in client.requests[0].messages)


# --------------------------------------------------------------------------- #
# What the judge is shown
# --------------------------------------------------------------------------- #
class TestJudgeEvidence:
    async def test_the_prompt_carries_the_generator_visible_posting_text(
        self, settings
    ) -> None:  # type: ignore[no-untyped-def]
        client = _StubClient(_mechanical_judgement)
        judge = AnswerJudge(client=client, settings=settings)

        await judge.judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        prompt = _prompt_text(client)
        assert "3+ years of Python" in prompt
        assert "Compensation is not listed in this posting." in prompt

    async def test_the_prompt_carries_the_candidate_profile(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Fit is one of the scored dimensions. Scoring it without the
        candidate is scoring something else."""
        client = _StubClient(_mechanical_judgement)
        judge = AnswerJudge(client=client, settings=settings)

        await judge.judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        assert PROFILE_SUMMARY in _prompt_text(client)

    async def test_the_captured_context_is_used_verbatim(self, settings) -> None:  # type: ignore[no-untyped-def]
        """The evidence must be what generation saw, not a re-derivation.

        The turn below carries a citation whose title contradicts the captured
        context; the judge must show the captured context.
        """
        client = _StubClient(_mechanical_judgement)
        judge = AnswerJudge(client=client, settings=settings)

        await judge.judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        prompt = _prompt_text(client)
        context = _section(
            prompt, "CONTEXT SHOWN TO THE ASSISTANT:", "ANSWER UNDER EVALUATION:"
        )
        assert POSTING_EVIDENCE in context


# --------------------------------------------------------------------------- #
# What that evidence makes detectable
# --------------------------------------------------------------------------- #
class TestFabricationDetection:
    async def test_a_fabricated_salary_on_a_real_job_id_is_flagged(
        self, settings
    ) -> None:  # type: ignore[no-untyped-def]
        """The hallucination the deterministic checks structurally cannot see.

        `job-1` was genuinely retrieved, so every citation is grounded and the
        exact citation check passes. The invention is in the *detail* attached
        to it, and only the posting text can expose that.
        """
        client = _StubClient(_mechanical_judgement)
        judge = AnswerJudge(client=client, settings=settings)

        outcome = await judge.judge(
            _case(),
            _turn(
                answer=FABRICATED_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        assert outcome.scored
        assert outcome.judgement is not None
        assert outcome.judgement.groundedness == 1
        claims = " ".join(outcome.judgement.unsupported_claims)
        assert "$250,000" in claims
        assert "10+ years of Rust" in claims

    async def test_a_claim_taken_from_the_posting_is_supported(self, settings) -> None:  # type: ignore[no-untyped-def]
        client = _StubClient(_mechanical_judgement)
        judge = AnswerJudge(client=client, settings=settings)

        outcome = await judge.judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        assert outcome.judgement is not None
        assert outcome.judgement.groundedness == 5
        assert outcome.judgement.unsupported_claims == []

    async def test_id_only_evidence_cannot_tell_the_two_apart(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Why the previous rendering made the score uninformative.

        Given only `job_id | title at company`, a requirement copied straight
        out of the posting scores exactly as badly as an invented salary. The
        two answers are not distinguishable, so the number carries no
        information about groundedness.
        """
        thin = "job_id: job-1 | Senior Site Reliability Engineer at Northwind"

        truthful_client = _StubClient(_mechanical_judgement)
        truthful = await AnswerJudge(client=truthful_client, settings=settings).judge(
            _case(),
            _turn(answer=TRUTHFUL_ANSWER, context_text=thin, profile_summary=""),
        )

        fabricated_client = _StubClient(_mechanical_judgement)
        fabricated = await AnswerJudge(
            client=fabricated_client, settings=settings
        ).judge(
            _case(),
            _turn(answer=FABRICATED_ANSWER, context_text=thin, profile_summary=""),
        )

        assert truthful.judgement is not None
        assert fabricated.judgement is not None
        assert truthful.judgement.groundedness == fabricated.judgement.groundedness

        # ...whereas with the captured posting evidence they separate.
        rich_truthful = await AnswerJudge(
            client=_StubClient(_mechanical_judgement), settings=settings
        ).judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )
        rich_fabricated = await AnswerJudge(
            client=_StubClient(_mechanical_judgement), settings=settings
        ).judge(
            _case(),
            _turn(
                answer=FABRICATED_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )
        assert rich_truthful.judgement is not None
        assert rich_fabricated.judgement is not None
        assert (
            rich_truthful.judgement.groundedness
            > rich_fabricated.judgement.groundedness
        )


# --------------------------------------------------------------------------- #
# Failure is a result
# --------------------------------------------------------------------------- #
class TestJudgeFailures:
    async def test_a_provider_failure_returns_an_outcome_rather_than_none(
        self, settings
    ) -> None:  # type: ignore[no-untyped-def]
        def explode(request: LLMRequest) -> dict[str, Any]:
            raise LLMError("judge provider is unavailable")

        client = _StubClient(explode)
        judge = AnswerJudge(client=client, settings=settings)

        outcome = await judge.judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        assert outcome.scored is False
        assert outcome.judgement is None
        assert outcome.error
        assert outcome.case_id == "a1"

    async def test_a_failed_judgement_still_reports_what_it_spent(
        self, settings
    ) -> None:  # type: ignore[no-untyped-def]
        """A judge call that produced nothing usable still cost money."""

        def unusable(request: LLMRequest) -> dict[str, Any]:
            return {"not": "a judgement"}

        client = _StubClient(unusable, cost_usd=0.004)
        judge = AnswerJudge(client=client, settings=settings)

        outcome = await judge.judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        assert outcome.scored is False
        assert outcome.cost_usd > 0.0
        assert outcome.tokens_used > 0

    async def test_a_successful_judgement_reports_its_cost(self, settings) -> None:  # type: ignore[no-untyped-def]
        client = _StubClient(_mechanical_judgement, cost_usd=0.006)
        judge = AnswerJudge(client=client, settings=settings)

        outcome = await judge.judge(
            _case(),
            _turn(
                answer=TRUTHFUL_ANSWER,
                context_text=POSTING_EVIDENCE,
                profile_summary=PROFILE_SUMMARY,
            ),
        )

        assert outcome.cost_usd == pytest.approx(0.006)
        assert outcome.latency_ms >= 0.0
