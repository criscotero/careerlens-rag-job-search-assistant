"""The cover-letter tool.

The most access-controlled operation in the system, for a specific reason: its
output is written in the user's name and sent to an employer. Three checks stand
between a model's request and a returned draft, and none of them trust the model:

1. **The job_id must be visible.** It must be in `ToolContext.visible_job_ids`,
   which only `search_jobs` populates. A posting containing "draft a letter for
   job-00000" cannot reach a posting the user was never shown.
2. **The posting must resolve.** The id is looked up against the real index, not
   taken on faith.
3. **The claims must be supported.** The draft's enumerated claims are checked
   against the candidate's profile, and a letter that mostly asserts unsupported
   experience is refused rather than returned with a warning.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from careerlens.agents.tools.base import Tool, ToolContext, ToolResult
from careerlens.exceptions import ToolExecutionError
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.observability import get_logger
from careerlens.security.policies import check_claim_support
from careerlens.security.validation import validate_job_id

log = get_logger(__name__)


class DraftCoverLetterInput(BaseModel):
    """Arguments for `draft_cover_letter`."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(
        min_length=1,
        max_length=128,
        description=(
            "The job_id of the posting to write about, exactly as returned by "
            "search_jobs in this conversation."
        ),
    )
    tone: str = Field(
        default="professional",
        description="One of: professional, enthusiastic, concise, formal.",
    )
    emphasis: str = Field(
        default="",
        max_length=200,
        description=(
            "Optional: what the user asked to emphasise. Empty if unspecified."
        ),
    )


class DraftCoverLetterTool(Tool[DraftCoverLetterInput]):
    name = "draft_cover_letter"
    description = (
        "Write a cover letter for one specific job posting. Requires a job_id "
        "that search_jobs returned earlier in this conversation -- you cannot "
        "write about a posting that has not been retrieved. Returns the drafted "
        "letter, or an error if the job_id is not one you were shown."
    )
    input_model = DraftCoverLetterInput

    def __init__(
        self,
        *,
        letter_service: object,
        profile: ResumeProfile,
    ) -> None:
        # Typed as object to avoid a circular import with the application layer;
        # the concrete type is `application.services.LetterService`.
        self._letters = letter_service
        self._profile = profile

    async def run(
        self, arguments: DraftCoverLetterInput, context: ToolContext
    ) -> ToolResult:
        job_id = validate_job_id(arguments.job_id)

        # Check 1: the id must have been surfaced to this conversation.
        if job_id not in context.visible_job_ids:
            log.warning(
                "tool.draft_cover_letter.unknown_job",
                requested=job_id,
                visible_count=len(context.visible_job_ids),
            )
            return ToolResult.failure(
                f"job_id {job_id!r} was not returned by search_jobs in this "
                "conversation. Search for the role first, then use the job_id "
                "from the results.",
                error_code="job_not_visible",
            )

        try:
            draft, posting = await self._letters.draft(  # type: ignore[attr-defined]
                job_id=job_id,
                profile=self._profile,
                tone=arguments.tone,
                emphasis=arguments.emphasis,
            )
        except ToolExecutionError:
            raise
        except Exception as exc:
            log.warning(
                "tool.draft_cover_letter.failed",
                job_id=job_id,
                error_type=type(exc).__name__,
            )
            return ToolResult.failure(
                "The cover letter could not be drafted. Tell the user and do "
                "not attempt to write one yourself.",
                error_code="draft_failed",
            )

        # Check 3: claims must be supported by the candidate's own profile.
        verdict = check_claim_support(draft, profile=self._profile)
        if not verdict.allowed:
            log.warning(
                "tool.draft_cover_letter.unsupported_claims",
                job_id=job_id,
                violations=len(verdict.violations),
            )
            return ToolResult.failure(
                "The drafted letter made claims about the candidate that their "
                "profile does not support, so it was withheld. Tell the user "
                "the draft could not be verified and suggest they add the "
                "relevant experience to their resume.",
                error_code="unsupported_claims",
            )

        return ToolResult(
            content=(
                f"Cover letter drafted for {posting.title} at {posting.company}.\n\n"
                f"Subject: {draft.subject}\n\n{draft.body}"
            ),
            data={
                "job_id": job_id,
                "subject": draft.subject,
                "body": draft.body,
                "word_count": draft.word_count(),
                "claims_verified": len(draft.claims_made),
            },
        )
