"""Retrieval and conversation endpoints."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, status

from careerlens.api.dependencies import Authenticated, IndexedContainer, RequestId
from careerlens.api.schemas.common import ErrorResponse, UsageInfo
from careerlens.api.schemas.search import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    JobResult,
    RecommendationOut,
    SearchRequest,
    SearchResponse,
)
from careerlens.domain.models import WorkMode
from careerlens.domain.services import explain_match
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.llm.schemas.search import SearchIntent
from careerlens.observability import get_logger
from careerlens.retrieval.retriever import RetrievalRequest

log = get_logger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["search"],
    responses={
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)


@router.post(
    "/search",
    response_model=SearchResponse,
    summary="Retrieve job postings (no LLM call)",
)
async def search(
    payload: SearchRequest,
    container: IndexedContainer,
    _auth: Authenticated,
) -> SearchResponse:
    """Pure retrieval.

    No model call, so this is deterministic, free, and fast -- typically single-
    digit milliseconds plus embedding time. It is also the endpoint the
    retrieval evaluation drives, which means the numbers in docs/evaluation.md
    describe exactly this code path.
    """
    assert container.retriever is not None

    profile = ResumeProfile(skills=payload.skills) if payload.skills else None
    intent = SearchIntent(
        search_query=payload.query,
        seniority=payload.seniority,
        work_mode=WorkMode.REMOTE if payload.remote_only else None,
    )

    result = container.retriever.retrieve(
        RetrievalRequest(
            query=payload.query,
            profile=profile,
            intent=intent,
            top_k=payload.top_k,
        )
    )

    # The match explanation is computed here, deterministically, rather than
    # asked of a model -- see domain/services.py.
    results: list[JobResult] = []
    for job in result.jobs:
        enriched = job
        if payload.skills:
            enriched = job.model_copy(
                update={
                    "explanation": explain_match(
                        job.posting,
                        candidate_skills=payload.skills,
                        matched_text=job.excerpt,
                    )
                }
            )
        results.append(JobResult.from_domain(enriched))

    return SearchResponse(
        query=result.query_text,
        results=results,
        total=len(results),
        latency_ms=round(result.latency_ms, 2),
        filters_relaxed=result.filters_relaxed,
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question and get a grounded, cited answer",
    status_code=status.HTTP_200_OK,
)
async def chat(
    payload: ChatRequest,
    container: IndexedContainer,
    request_id: RequestId,
    _auth: Authenticated,
) -> ChatResponse:
    """One conversational turn.

    All orchestration lives in `AnswerTurn`; this function only translates
    between the wire contract and the use case. That is what keeps the API and
    the Chainlit UI behaviourally identical.
    """
    assert container.answer_turn is not None

    session_id = payload.session_id or secrets.token_urlsafe(16).replace("-", "_")

    result = await container.answer_turn.execute(
        message=payload.message,
        session_id=session_id,
        request_id=request_id,
    )

    return ChatResponse(
        answer=result.answer,
        session_id=session_id,
        citations=[CitationOut.from_domain(c) for c in result.citations],
        recommendations=[RecommendationOut(**r) for r in result.recommendations],
        followup_question=result.followup_question,
        strategy=str(result.strategy),
        grounded=result.grounded,
        degraded=result.degraded,
        insufficient_context=result.insufficient_context,
        usage=UsageInfo(
            input_tokens=0,
            output_tokens=0,
            estimated_cost_usd=round(result.cost_usd, 6),
            model_calls=result.model_calls,
            latency_ms=round(result.latency_ms, 2),
        ),
        request_id=request_id,
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation and its stored profile",
)
async def delete_session(
    session_id: str,
    container: IndexedContainer,
    _auth: Authenticated,
) -> None:
    """Erase a session.

    Sessions hold resume-derived personal data. A user must be able to remove it
    on request, and 204 is returned whether or not the session existed so the
    endpoint cannot be used to probe which session ids are live.
    """
    from careerlens.security.validation import validate_session_id

    validated = validate_session_id(session_id)
    if validated:
        dropped = container.sessions.drop(validated)
        log.info("session.deleted", found=dropped)
