"""Resume submission and profile extraction."""

from __future__ import annotations

import io
import secrets

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from careerlens.api.dependencies import Authenticated, Container, RequestId
from careerlens.api.schemas.common import ErrorResponse, UsageInfo
from careerlens.api.schemas.profile import ProfileResponse, ResumeTextRequest
from careerlens.exceptions import DocumentParseError
from careerlens.llm.reliability import RequestBudget
from careerlens.observability import get_logger
from careerlens.security.validation import extract_text_from_pdf, validate_session_id

log = get_logger(__name__)

router = APIRouter(
    prefix="/v1",
    tags=["profile"],
    responses={401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)


@router.post(
    "/resume/text",
    response_model=ProfileResponse,
    summary="Extract a profile from resume text",
)
async def submit_resume_text(
    payload: ResumeTextRequest,
    container: Container,
    request_id: RequestId,
    _auth: Authenticated,
) -> ProfileResponse:
    """Extract a structured profile from plain text.

    The extracted profile is returned so the user can verify it. That is not a
    courtesy: a bad extraction silently degrades every subsequent search, and
    this is the only point at which a person can catch one.
    """
    assert container.profiles is not None

    session_id = validate_session_id(payload.session_id) or _new_session_id()
    budget = _budget(container)

    profile = await container.profiles.extract(payload.resume_text, budget=budget)

    conversation = container.sessions.get_or_create(session_id)
    conversation.profile = profile

    return ProfileResponse.from_domain(
        profile,
        session_id=session_id,
        usage=_usage(budget),
        request_id=request_id,
    )


@router.post(
    "/resume/upload",
    response_model=ProfileResponse,
    summary="Extract a profile from an uploaded PDF",
)
async def upload_resume(
    container: Container,
    request_id: RequestId,
    _auth: Authenticated,
    file: UploadFile = File(..., description="Resume as a PDF"),  # noqa: B008
    session_id: str | None = Form(default=None),
) -> ProfileResponse:
    """Upload a resume PDF.

    The upload path is the highest-risk input in the system: a parser handling
    attacker-controlled binary data. It is bounded three ways -- declared
    content type, actual bytes read, and page count inside the extractor -- and
    the file is never written to disk.
    """
    assert container.profiles is not None

    validated_session = validate_session_id(session_id) or _new_session_id()
    max_bytes = container.settings.api.max_upload_bytes

    if file.content_type not in {"application/pdf", "application/x-pdf"}:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail={
                "error_code": "unsupported_media_type",
                "message": "Only PDF uploads are accepted",
                "details": {"received": file.content_type or "unknown"},
            },
        )

    # Read with a hard cap rather than trusting Content-Length, which a client
    # controls. One extra byte is read so an exactly-at-limit file is accepted
    # and an over-limit one is detected without buffering all of it.
    payload = await file.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "error_code": "request_too_large",
                "message": "The uploaded file is too large",
                "details": {"max_bytes": max_bytes},
            },
        )
    if not payload:
        raise DocumentParseError("The uploaded file is empty")

    log.info("resume.uploaded", size_bytes=len(payload))

    # Parsing is CPU-bound and pypdf is synchronous; running it inline would
    # block the event loop for every other in-flight request.
    import anyio

    text = await anyio.to_thread.run_sync(
        lambda: extract_text_from_pdf(io.BytesIO(payload), max_bytes=max_bytes)
    )

    budget = _budget(container)
    profile = await container.profiles.extract(text, budget=budget)

    conversation = container.sessions.get_or_create(validated_session)
    conversation.profile = profile

    return ProfileResponse.from_domain(
        profile,
        session_id=validated_session,
        usage=_usage(budget),
        request_id=request_id,
    )


@router.get(
    "/sessions/{session_id}/profile",
    response_model=ProfileResponse,
    summary="Read the profile stored on a session",
)
async def get_profile(
    session_id: str,
    container: Container,
    request_id: RequestId,
    _auth: Authenticated,
) -> ProfileResponse:
    validated = validate_session_id(session_id)
    conversation = container.sessions.get(validated) if validated else None
    if conversation is None or conversation.profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error_code": "not_found",
                "message": "No profile is stored for this session",
            },
        )
    return ProfileResponse.from_domain(
        conversation.profile,
        session_id=conversation.session_id,
        usage=UsageInfo(),
        request_id=request_id,
    )


def _new_session_id() -> str:
    return secrets.token_urlsafe(16).replace("-", "_")


def _budget(container: Container) -> RequestBudget:
    return RequestBudget(
        max_tokens=container.settings.llm.request_token_budget,
        max_cost_usd=container.settings.llm.request_cost_budget_usd,
    )


def _usage(budget: RequestBudget) -> UsageInfo:
    return UsageInfo(
        estimated_cost_usd=round(budget.cost_usd, 6),
        model_calls=budget.calls,
    )
