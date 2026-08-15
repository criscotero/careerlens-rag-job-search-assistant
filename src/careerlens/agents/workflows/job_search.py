"""The deterministic job-search workflow.

This is the default path and serves the large majority of requests:

    understand (LLM, schema)  ->  retrieve (code)  ->  build context (code)
      ->  generate (LLM, schema)  ->  verify citations (code)

Compared with running the same task through an agent, this has: a fixed number
of model calls (two), no possibility of the model declining to search, no
planning round trip, and a shape that can be evaluated stage by stage -- the
retrieval evaluation measures the middle of this pipeline directly, which is not
possible when retrieval happens inside a tool the model may or may not call.

The two LLM calls are also the two places where an LLM is genuinely needed:
interpreting an ambiguous natural-language request, and writing an explanation.
Choosing which postings to show, filtering them, ranking them, scoring skill
overlap, and checking the answer are all done in code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from careerlens.config import Settings
from careerlens.domain.models import Citation
from careerlens.exceptions import (
    LLMError,
    RetrievalError,
    StructuredOutputError,
)
from careerlens.llm.client import LLMRequest
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.schemas.answer import GroundedAnswer
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.llm.schemas.search import SearchIntent
from careerlens.llm.structured_output import generate_structured
from careerlens.observability import get_logger, span
from careerlens.observability.metrics import llm_fallbacks
from careerlens.retrieval.context import (
    BuiltContext,
    build_context,
    render_conversation,
)
from careerlens.retrieval.retriever import (
    HybridRetriever,
    RetrievalRequest,
    RetrievalResult,
)
from careerlens.security.policies import PolicyVerdict, enforce_grounding

log = get_logger(__name__)


@dataclass(slots=True)
class WorkflowResult:
    """Everything one turn produced, including how it was produced."""

    answer: GroundedAnswer
    citations: tuple[Citation, ...] = ()
    retrieval: RetrievalResult | None = None
    #: The rendered posting block and the profile line exactly as the generator
    #: saw them. Kept so the offline judge can score the answer against the
    #: evidence that produced it rather than against a fresh retrieval, which
    #: would be a different measurement wearing the same name.
    context: BuiltContext | None = None
    profile_summary: str = ""
    grounding: PolicyVerdict | None = None
    degraded: bool = False
    degraded_reason: str = ""
    tokens_used: int = 0
    cost_usd: float = 0.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    def as_log_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "recommendations": len(self.answer.recommendations),
            "insufficient_context": self.answer.insufficient_context,
            "degraded": self.degraded,
            "tokens_used": self.tokens_used,
            "cost_usd": round(self.cost_usd, 6),
        }
        if self.degraded_reason:
            fields["degraded_reason"] = self.degraded_reason
        if self.retrieval is not None:
            fields.update(self.retrieval.telemetry())
        if self.grounding is not None:
            fields["grounding"] = self.grounding.summary
        return fields


class JobSearchWorkflow:
    """The fixed pipeline."""

    def __init__(
        self,
        *,
        client: Any,
        retriever: HybridRetriever,
        settings: Settings,
    ) -> None:
        self._client = client
        self._retriever = retriever
        self._settings = settings
        from careerlens.llm.prompts import get_registry

        self._prompts = get_registry()

    # ------------------------------------------------------------------ #
    async def understand(
        self,
        message: str,
        *,
        profile: ResumeProfile | None,
        budget: RequestBudget,
    ) -> SearchIntent:
        """Extract a structured intent, degrading to a literal query on failure.

        An extraction failure must not fail the request. Searching for the
        user's raw text with no filters is a perfectly serviceable fallback --
        worse ranking, still a real answer.
        """
        prompt = self._prompts.render(
            "query_understanding",
            user_message=message,
            profile_summary=(
                profile.summary_line() if profile else "(no profile provided)"
            ),
        )
        request = LLMRequest(
            messages=prompt.messages,
            role=prompt.role,
            temperature=prompt.temperature or 0.0,
            max_output_tokens=prompt.max_output_tokens,
            prompt_name=prompt.name,
            prompt_version=prompt.version,
        )

        try:
            with span("workflow.understand"):
                intent, _ = await generate_structured(
                    self._client, request, SearchIntent, budget=budget
                )
            return intent
        except (LLMError, StructuredOutputError) as exc:
            log.warning(
                "workflow.understand_failed",
                error_code=getattr(exc, "error_code", "unknown"),
                fallback="literal query, no filters",
            )
            llm_fallbacks.labels(
                "understand", getattr(exc, "error_code", "unknown")
            ).inc()
            return SearchIntent(search_query=message, is_job_search=True)

    # ------------------------------------------------------------------ #
    async def run(
        self,
        *,
        message: str,
        intent: SearchIntent,
        profile: ResumeProfile | None,
        history: list[tuple[str, str]],
        budget: RequestBudget,
    ) -> WorkflowResult:
        """Retrieve, generate, and verify."""
        timings: dict[str, float] = {}
        profile_summary = profile.summary_line() if profile else "(no profile provided)"

        # --- retrieve -------------------------------------------------- #
        try:
            with span("workflow.retrieve") as retrieval_span:
                retrieval = self._retriever.retrieve(
                    RetrievalRequest(
                        query=message,
                        profile=profile,
                        intent=intent,
                        top_k=self._settings.retrieval.top_k_jobs,
                    )
                )
                timings["retrieve"] = retrieval_span.elapsed_ms
        except RetrievalError as exc:
            # Retrieval is the whole point of this path. Without it there is no
            # grounded answer to give, and generating an ungrounded one would be
            # the worst available option.
            log.error("workflow.retrieval_failed", error_code=exc.error_code)
            llm_fallbacks.labels("search_jobs", exc.error_code).inc()
            return WorkflowResult(
                answer=GroundedAnswer(
                    answer=(
                        "Job search is temporarily unavailable, so I cannot "
                        "look up postings right now. Please try again shortly."
                    ),
                    insufficient_context=True,
                ),
                profile_summary=profile_summary,
                degraded=True,
                degraded_reason=exc.error_code,
                stage_timings_ms=timings,
            )

        # --- build context --------------------------------------------- #
        with span("workflow.build_context", jobs=len(retrieval.jobs)) as context_span:
            built = build_context(
                retrieval.jobs,
                profile=profile,
                char_budget=self._settings.retrieval.context_char_budget,
                sanitize=self._settings.security.sanitize_retrieved_documents,
            )
            timings["build_context"] = context_span.elapsed_ms

        # --- generate --------------------------------------------------- #
        prompt = self._prompts.render(
            "job_answer",
            profile_summary=profile_summary,
            conversation=render_conversation(history),
            job_postings=built.text,
            match_notes=built.match_notes,
            user_message=message,
        )
        request = LLMRequest(
            messages=prompt.messages,
            role=prompt.role,
            temperature=prompt.temperature or 0.0,
            max_output_tokens=prompt.max_output_tokens,
            prompt_name=prompt.name,
            prompt_version=prompt.version,
        )

        try:
            with span("workflow.generate") as generate_span:
                answer, response = await generate_structured(
                    self._client, request, GroundedAnswer, budget=budget
                )
                timings["generate"] = generate_span.elapsed_ms
        except (LLMError, StructuredOutputError) as exc:
            # The postings were retrieved successfully; only the prose failed.
            # Listing them without commentary is a genuinely useful degraded
            # answer, and it is fully grounded by construction.
            log.warning(
                "workflow.generation_failed",
                error_code=getattr(exc, "error_code", "unknown"),
                fallback="listing retrieved postings without commentary",
            )
            llm_fallbacks.labels("answer", getattr(exc, "error_code", "unknown")).inc()
            return WorkflowResult(
                answer=_listing_fallback(retrieval),
                citations=built.citations,
                retrieval=retrieval,
                context=built,
                profile_summary=profile_summary,
                degraded=True,
                degraded_reason=getattr(exc, "error_code", "unknown"),
                stage_timings_ms=timings,
            )

        # --- verify ------------------------------------------------------ #
        with span("workflow.verify") as verify_span:
            safe_answer, verdict = enforce_grounding(
                answer,
                retrieved_job_ids=built.included_job_ids,
                strict=self._settings.security.enforce_citation_grounding,
            )
            timings["verify"] = verify_span.elapsed_ms

        cited = safe_answer.cited_job_ids
        result = WorkflowResult(
            answer=safe_answer,
            citations=tuple(c for c in built.citations if c.job_id in cited),
            retrieval=retrieval,
            context=built,
            profile_summary=profile_summary,
            grounding=verdict,
            degraded=not verdict.allowed,
            degraded_reason="" if verdict.allowed else "ungrounded_citations",
            tokens_used=response.usage.total_tokens,
            cost_usd=response.cost_usd,
            stage_timings_ms=timings,
        )
        log.info("workflow.completed", **result.as_log_fields())
        return result


def _listing_fallback(retrieval: RetrievalResult) -> GroundedAnswer:
    """Present retrieved postings when generation fails.

    Grounded by construction: it contains only what retrieval returned, so it
    cannot hallucinate, and it is genuinely useful -- the user asked for jobs and
    these are the jobs.
    """
    if retrieval.is_empty:
        return GroundedAnswer(
            answer=(
                "No postings in the indexed corpus matched your search, and I "
                "was unable to generate further guidance. Try broadening your "
                "search terms."
            ),
            insufficient_context=True,
        )

    lines = [
        "I found these postings but could not generate a full analysis. "
        "Here are the matches:",
        "",
    ]
    for job in retrieval.jobs:
        posting = job.posting
        location = f" — {posting.location}" if posting.location else ""
        lines.append(f"{job.rank}. **{posting.title}** at {posting.company}{location}")
        if posting.url:
            lines.append(f"   {posting.url}")

    return GroundedAnswer(
        answer="\n".join(lines),
        recommendations=[],
        followup_question="Would you like me to try again?",
    )
