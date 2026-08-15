"""The one use case every entry point calls.

`AnswerTurn.execute()` serves a single conversational turn. The API and the
Chainlit UI both call it and neither contains any orchestration logic of its
own -- which is what keeps the two surfaces behaviourally identical and makes
the whole system testable without HTTP.

The shape of a turn:

    validate input (code)
      -> load session (code)
      -> understand intent (LLM, schema-constrained)
      -> select strategy (code, deterministic)
      -> CHAT | WORKFLOW | AGENT
      -> verify grounding (code)
      -> record turn (code)

Every arrow between LLM steps is deterministic code. The model never decides
which path runs, never decides whether its own output is acceptable, and never
sees a decision it could steer with retrieved content.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from careerlens.agents.policies import AgentLimits, Strategy, select_strategy
from careerlens.agents.tools import (
    DraftCoverLetterTool,
    SearchJobsTool,
    ToolContext,
    ToolRegistry,
)
from careerlens.agents.workflows import AgentLoop, JobSearchWorkflow
from careerlens.agents.workflows.agent_loop import AgentOutcome
from careerlens.application.services.letter_service import LetterService
from careerlens.application.state import Conversation, ConversationStore
from careerlens.config import Settings
from careerlens.domain.models import Citation
from careerlens.exceptions import (
    BudgetExceededError,
    LLMError,
    StructuredOutputError,
)
from careerlens.llm.client import LLMRequest, Message, Role
from careerlens.llm.prompts import get_registry
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.schemas.answer import GroundedAnswer
from careerlens.llm.schemas.search import SearchIntent
from careerlens.llm.structured_output import generate_structured
from careerlens.observability import get_logger, span
from careerlens.observability.metrics import llm_fallbacks
from careerlens.retrieval.context import render_conversation
from careerlens.retrieval.retriever import HybridRetriever
from careerlens.security.policies import enforce_grounding
from careerlens.security.validation import validate_query

log = get_logger(__name__)


@dataclass(slots=True)
class TurnResult:
    """What one turn produced, for the API and the UI to render."""

    answer: str
    strategy: Strategy = Strategy.WORKFLOW
    citations: tuple[Citation, ...] = ()
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    followup_question: str = ""
    insufficient_context: bool = False

    degraded: bool = False
    degraded_reason: str = ""
    grounded: bool = True

    tokens_used: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model_calls: int = 0
    retrieved_job_ids: tuple[str, ...] = ()
    agent_iterations: int = 0
    tools_used: tuple[str, ...] = ()
    #: Ordered record of the tool calls this turn made. See `AgentTrace`.
    tool_calls: tuple[dict[str, Any], ...] = ()

    # --- what the generator was shown ---------------------------------- #
    # Captured here, at generation time, rather than reconstructed later. An
    # offline judge that re-retrieves is scoring the answer against context the
    # generator never had, which is a different measurement with the same name.
    #: The sanitised posting block, verbatim.
    context_text: str = ""
    #: The sanitised one-line profile the prompt carried, verbatim.
    profile_summary: str = ""
    #: The deterministic skill-overlap analysis handed to the generator.
    match_notes: str = ""

    def as_log_fields(self) -> dict[str, Any]:
        return {
            "strategy": str(self.strategy),
            "citations": len(self.citations),
            "degraded": self.degraded,
            "grounded": self.grounded,
            "tokens_used": self.tokens_used,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 2),
            "model_calls": self.model_calls,
        }


class AnswerTurn:
    """Serves one conversational turn."""

    def __init__(
        self,
        *,
        client: Any,
        retriever: HybridRetriever,
        settings: Settings,
        sessions: ConversationStore,
    ) -> None:
        self._client = client
        self._retriever = retriever
        self._settings = settings
        self._sessions = sessions
        self._workflow = JobSearchWorkflow(
            client=client, retriever=retriever, settings=settings
        )
        self._letters = LetterService(client=client, retriever=retriever)
        self._prompts = get_registry()

    # ------------------------------------------------------------------ #
    async def execute(
        self,
        *,
        message: str,
        session_id: str,
        request_id: str,
    ) -> TurnResult:
        started = time.perf_counter()

        cleaned = validate_query(
            message, max_chars=self._settings.security.max_query_chars
        )
        conversation = self._sessions.get_or_create(session_id)
        budget = self._new_budget()

        with span("use_case.answer_turn", session_id=session_id):
            try:
                intent = await self._workflow.understand(
                    cleaned, profile=conversation.profile, budget=budget
                )
                strategy = select_strategy(
                    intent,
                    agent_enabled=self._settings.agent.enabled,
                    has_profile=conversation.profile is not None,
                )

                if strategy is Strategy.CHAT:
                    result = await self._chat(cleaned, conversation, budget)
                elif strategy is Strategy.AGENT:
                    result = await self._agent(
                        cleaned, conversation, budget, request_id
                    )
                else:
                    result = await self._search(cleaned, conversation, intent, budget)

            except BudgetExceededError as exc:
                log.warning(
                    "turn.budget_exceeded", limit_type=exc.context.get("limit_type")
                )
                llm_fallbacks.labels("answer_turn", exc.error_code).inc()
                result = TurnResult(
                    answer=(
                        "This request exceeded its processing budget. Please "
                        "try a more specific question."
                    ),
                    degraded=True,
                    degraded_reason=exc.error_code,
                )
            except LLMError as exc:
                # Provider outage, timeout, rate limit -- all already retried by
                # the client. Nothing left but an honest message.
                log.warning("turn.llm_failed", error_code=exc.error_code)
                llm_fallbacks.labels("answer_turn", exc.error_code).inc()
                result = TurnResult(
                    answer=(
                        "I could not reach the language model to answer this. "
                        "Please try again in a moment."
                    ),
                    degraded=True,
                    degraded_reason=exc.error_code,
                )

        result.latency_ms = (time.perf_counter() - started) * 1000.0
        result.tokens_used = budget.tokens_used
        result.cost_usd = budget.cost_usd
        result.model_calls = budget.calls

        conversation.add_turn(cleaned, result.answer)
        log.info("turn.completed", **result.as_log_fields())
        return result

    # ------------------------------------------------------------------ #
    def _new_budget(self) -> RequestBudget:
        return RequestBudget(
            max_tokens=self._settings.llm.request_token_budget,
            max_cost_usd=self._settings.llm.request_cost_budget_usd,
        )

    async def _chat(
        self, message: str, conversation: Conversation, budget: RequestBudget
    ) -> TurnResult:
        """General career conversation: no retrieval, no citations."""
        profile_summary = (
            conversation.profile.summary_line()
            if conversation.profile
            else "(no profile provided)"
        )
        prompt = self._prompts.render(
            "career_chat",
            profile_summary=profile_summary,
            conversation=render_conversation(conversation.history()),
            user_message=message,
        )
        response = await self._client.generate(
            LLMRequest(
                messages=prompt.messages,
                role=prompt.role,
                temperature=prompt.temperature or 0.0,
                max_output_tokens=prompt.max_output_tokens,
                prompt_name=prompt.name,
                prompt_version=prompt.version,
            ),
            budget=budget,
        )
        return TurnResult(
            answer=response.text,
            strategy=Strategy.CHAT,
            # The chat path retrieves nothing by design, and saying so is part
            # of the record: a judge scoring "is every claim supported by the
            # context" needs to know there was no context rather than infer it.
            context_text=_NO_RETRIEVAL_CONTEXT,
            profile_summary=profile_summary,
        )

    async def _search(
        self,
        message: str,
        conversation: Conversation,
        intent: SearchIntent,
        budget: RequestBudget,
    ) -> TurnResult:
        """The deterministic workflow."""
        outcome = await self._workflow.run(
            message=message,
            intent=intent,
            profile=conversation.profile,
            history=conversation.history(),
            budget=budget,
        )

        if outcome.retrieval is not None:
            conversation.note_visible(outcome.retrieval.job_ids)

        answer = outcome.answer
        return TurnResult(
            answer=answer.answer,
            strategy=Strategy.WORKFLOW,
            citations=outcome.citations,
            recommendations=[
                {
                    "job_id": rec.job_id,
                    "why_it_fits": rec.why_it_fits,
                    "concerns": rec.concerns,
                }
                for rec in answer.recommendations
            ],
            followup_question=answer.followup_question,
            insufficient_context=answer.insufficient_context,
            degraded=outcome.degraded,
            degraded_reason=outcome.degraded_reason,
            grounded=outcome.grounding.allowed if outcome.grounding else True,
            retrieved_job_ids=tuple(
                j.job_id for j in (outcome.retrieval.jobs if outcome.retrieval else [])
            ),
            context_text=outcome.context.text if outcome.context else "",
            profile_summary=outcome.profile_summary,
            match_notes=outcome.context.match_notes if outcome.context else "",
        )

    async def _agent(
        self,
        message: str,
        conversation: Conversation,
        budget: RequestBudget,
        request_id: str,
    ) -> TurnResult:
        """The bounded tool-calling loop, for genuinely multi-step requests."""
        profile = conversation.profile
        assert profile is not None

        limits = AgentLimits.from_settings(self._settings.agent)
        registry = ToolRegistry(
            [
                SearchJobsTool(self._retriever, profile=profile),
                DraftCoverLetterTool(letter_service=self._letters, profile=profile),
            ],
            allowed=list(limits.allowed_tools),
        )

        prompt = self._prompts.render(
            "agent_system",
            profile_summary=profile.summary_line(),
            iteration_budget=str(limits.max_iterations),
        )
        history = render_conversation(conversation.history())
        messages = list(prompt.messages)
        if history != "(no previous messages)":
            messages.append(Message.user(f"Recent conversation:\n{history}"))
        messages.append(Message.user(message))

        loop = AgentLoop(
            client=self._client,
            registry=registry,
            limits=limits,
            role=prompt.role,
        )
        outcome = await loop.run(
            messages=messages,
            tool_context=ToolContext(
                request_id=request_id,
                session_id=conversation.session_id,
                permissions=frozenset({"search", "draft"}),
                visible_job_ids=frozenset(conversation.visible_job_ids),
            ),
            budget=budget,
            prompt_name=prompt.name,
            prompt_version=prompt.version,
        )

        conversation.note_visible(outcome.visible_job_ids)

        common = {
            "strategy": Strategy.AGENT,
            "agent_iterations": outcome.trace.iterations,
            "tools_used": tuple(call["tool"] for call in outcome.trace.tool_calls),
            "tool_calls": tuple(outcome.trace.tool_calls),
            "retrieved_job_ids": tuple(sorted(outcome.visible_job_ids)),
            # On this path the postings the model saw are the tool results
            # themselves, so that is what is captured -- not the thinner
            # evidence index the synthesis step is given.
            "context_text": _render_tool_evidence(outcome),
            "profile_summary": profile.summary_line(),
        }

        # The loop answers in prose, because mixing tool calling with strict
        # structured output is poorly supported across providers. One extra call
        # restructures it into the same schema the workflow returns, so the
        # agent path is verified by the same citation check rather than by a
        # regex over prose. See the agent_synthesis prompt.
        structured = await self._synthesise_agent_answer(outcome, budget=budget)

        if structured is None:
            # Synthesis failed (budget exhausted, provider error, schema
            # violation). Fall back to the prose answer and the weaker check,
            # and say that we degraded rather than pretending we did not.
            grounded, reason = _check_prose_grounding(
                outcome.text, outcome.visible_job_ids
            )
            log.warning("agent.synthesis_unavailable", grounded=grounded)
            return TurnResult(
                answer=outcome.text if grounded else _UNGROUNDED_AGENT_MESSAGE,
                degraded=True,
                degraded_reason=reason or "synthesis_unavailable",
                grounded=grounded,
                **common,  # type: ignore[arg-type]
            )

        safe, verdict = enforce_grounding(
            structured,
            retrieved_job_ids=outcome.visible_job_ids,
            strict=self._settings.security.enforce_citation_grounding,
        )
        cited = safe.cited_job_ids

        return TurnResult(
            answer=safe.answer,
            citations=tuple(
                Citation(
                    job_id=job_id,
                    title=str(outcome.evidence.get(job_id, {}).get("title", "")),
                    company=str(outcome.evidence.get(job_id, {}).get("company", "")),
                    url=str(outcome.evidence.get(job_id, {}).get("url", "")),
                    rank=int(outcome.evidence.get(job_id, {}).get("rank", 0) or 0),
                )
                for job_id in sorted(cited)
            ),
            recommendations=[
                {
                    "job_id": rec.job_id,
                    "why_it_fits": rec.why_it_fits,
                    "concerns": rec.concerns,
                }
                for rec in safe.recommendations
            ],
            followup_question=safe.followup_question,
            insufficient_context=safe.insufficient_context,
            degraded=not verdict.allowed,
            degraded_reason="" if verdict.allowed else "ungrounded_citations",
            grounded=verdict.allowed,
            **common,  # type: ignore[arg-type]
        )

    async def _synthesise_agent_answer(
        self, outcome: AgentOutcome, *, budget: RequestBudget
    ) -> GroundedAnswer | None:
        """Restructure the loop's prose into a verifiable `GroundedAnswer`.

        Returns None on any failure, so a synthesis problem degrades the agent
        path to its previous behaviour rather than failing the request.
        """
        if not outcome.text.strip():
            return None

        prompt = self._prompts.render(
            "agent_synthesis",
            draft_answer=outcome.text,
            evidence=_render_evidence(outcome),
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
            with span("agent.synthesise"):
                answer, _ = await generate_structured(
                    self._client, request, GroundedAnswer, budget=budget
                )
        except (LLMError, StructuredOutputError, BudgetExceededError) as exc:
            log.warning(
                "agent.synthesis_failed",
                error_code=getattr(exc, "error_code", "unknown"),
            )
            return None
        return answer


#: Recorded as the context for a turn that deliberately did not retrieve.
_NO_RETRIEVAL_CONTEXT = (
    "(no job postings were retrieved: this turn was routed to the general "
    "career-advice path, which has no access to the corpus)"
)

#: Characters of tool output captured as the agent path's evidence record.
#: Generous, because this is written to a result file rather than to a prompt.
_MAX_CAPTURED_TOOL_EVIDENCE_CHARS = 20_000


def _render_tool_evidence(outcome: AgentOutcome) -> str:
    """The postings the agent actually read, taken from its own transcript.

    On the agent path the model's evidence is the tool results in the
    transcript, which carry the same rendered posting blocks the workflow path
    builds. Reconstructing them from `outcome.evidence` instead would record
    ids and titles and quietly drop the posting text -- the part that makes a
    fabricated requirement or salary detectable.
    """
    blocks = [
        f"[{message.name}]\n{message.content}"
        for message in outcome.messages
        if message.role is Role.TOOL and message.content.strip()
    ]
    if not blocks:
        return "(no tool returned any job postings for this query)"
    return "\n\n".join(blocks)[:_MAX_CAPTURED_TOOL_EVIDENCE_CHARS]


#: Postings shown to the synthesis step. Capped so a wide search cannot push
#: the synthesis prompt past its own budget.
_MAX_EVIDENCE_ROWS = 12


def _render_evidence(outcome: AgentOutcome) -> str:
    """The postings the synthesis step is allowed to cite.

    Built from what the tools actually returned, not from the loop's prose, so
    the evidence block cannot inherit a posting the model invented.
    """
    if not outcome.evidence:
        if outcome.visible_job_ids:
            # Ids surfaced without structured detail: still citable, just bare.
            return "\n".join(
                f"job_id: {job_id}" for job_id in sorted(outcome.visible_job_ids)
            )
        return "(no job postings were returned by any tool)"

    rows = sorted(
        outcome.evidence.values(),
        key=lambda job: int(job.get("rank", 0) or 0),
    )[:_MAX_EVIDENCE_ROWS]
    return "\n".join(
        f"job_id: {job.get('job_id', '')} | {job.get('title', '')}"
        f" at {job.get('company', '')}"
        + (f" ({job['location']})" if job.get("location") else "")
        for job in rows
    )


_UNGROUNDED_AGENT_MESSAGE = (
    "I could not produce a reliable answer: the draft referred to job postings "
    "that were not in the search results, so it has been withheld. Please try "
    "rephrasing your request."
)


def _check_prose_grounding(
    text: str, visible_job_ids: frozenset[str]
) -> tuple[bool, str]:
    """Verify job ids mentioned in free text were actually surfaced.

    Weaker than the schema-based check on the workflow path -- it can only see
    ids the model wrote out literally -- so the agent path is the less-verified
    of the two. That asymmetry is one of the reasons the workflow is the
    default. Recorded as a known limitation in docs/evaluation.md.
    """
    import re

    mentioned = set(re.findall(r"\bjob-[A-Za-z0-9]+\b", text))
    ungrounded = mentioned - set(visible_job_ids)
    if ungrounded:
        log.warning(
            "agent.ungrounded_ids",
            ungrounded=sorted(ungrounded)[:5],
            visible=len(visible_job_ids),
        )
        return False, "ungrounded_citations"
    return True, ""
