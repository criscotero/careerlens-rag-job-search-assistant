"""Cover-letter drafting endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from careerlens.api.dependencies import Authenticated, IndexedContainer, RequestId
from careerlens.api.schemas.common import ErrorResponse, UsageInfo
from careerlens.api.schemas.letters import CoverLetterRequest, CoverLetterResponse
from careerlens.exceptions import PolicyViolationError, ToolExecutionError
from careerlens.llm.reliability import RequestBudget
from careerlens.observability import get_logger
from careerlens.security.policies import check_claim_support
from careerlens.security.validation import validate_job_id, validate_session_id

log = get_logger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["letters"],
    responses={
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)


@router.post(
    "/cover-letter",
    response_model=CoverLetterResponse,
    summary="Draft a cover letter for a posting",
)
async def draft_cover_letter(
    payload: CoverLetterRequest,
    container: IndexedContainer,
    request_id: RequestId,
    _auth: Authenticated,
) -> CoverLetterResponse:
    """Draft a letter for one posting, from the session's stored profile.

    Two deterministic gates stand between the request and a returned draft:

    1. the session must hold a profile -- there is nothing to write from
       otherwise, and a letter about a generic candidate is worse than none;
    2. the draft's enumerated claims must be supported by that profile. A letter
       asserting experience the candidate does not have goes to a real employer
       under their name, so an unverifiable draft is refused rather than
       returned with a caveat.
    """
    assert container.letters is not None

    session_id = validate_session_id(payload.session_id)
    conversation = container.sessions.get(session_id) if session_id else None
    if conversation is None or conversation.profile is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "profile_required",
                "message": (
                    "A cover letter needs a candidate profile. Submit a resume "
                    "to this session first via /v1/resume/text or "
                    "/v1/resume/upload."
                ),
            },
        )

    job_id = validate_job_id(payload.job_id)
    budget = RequestBudget(
        max_tokens=container.settings.llm.request_token_budget,
        max_cost_usd=container.settings.llm.request_cost_budget_usd,
    )

    try:
        draft, posting = await container.letters.draft(
            job_id=job_id,
            profile=conversation.profile,
            tone=payload.tone,
            emphasis=payload.emphasis,
            budget=budget,
        )
    except ToolExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error_code": "job_not_found",
                "message": "That job_id is not in the index",
                "details": {"job_id": job_id},
            },
        ) from exc

    verdict = check_claim_support(draft, profile=conversation.profile)
    if not verdict.allowed:
        log.warning(
            "letter.rejected",
            job_id=job_id,
            violations=len(verdict.violations),
            **dict(verdict.details),
        )
        raise PolicyViolationError(
            "The drafted letter made claims that your profile does not support, "
            "so it was withheld.",
            reason="unsupported_claims",
            hint=(
                "Add the relevant experience to your resume and resubmit it, "
                "or choose a posting that better matches your background."
            ),
        )

    return CoverLetterResponse(
        job_id=job_id,
        job_title=posting.title,
        company=posting.company,
        subject=draft.subject,
        body=draft.body,
        word_count=draft.word_count(),
        claims_made=draft.claims_made,
        claims_verified=len(draft.claims_made) - len(verdict.violations),
        usage=UsageInfo(
            estimated_cost_usd=round(budget.cost_usd, 6),
            model_calls=budget.calls,
        ),
        request_id=request_id,
    )
