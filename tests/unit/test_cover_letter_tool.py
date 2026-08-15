"""The cover-letter tool's guards.

This tool produces the highest-harm output the system can: a letter written in
the user's name and sent to a real employer. Three checks stand between a model
asking for a draft and getting one, and none of them trust the model. They were
the least-covered code in the project, which is the wrong place for a coverage
gap.
"""

from __future__ import annotations

from typing import Any

import pytest

from careerlens.agents.tools import ToolContext
from careerlens.agents.tools.draft_cover_letter import DraftCoverLetterTool
from careerlens.domain.models import JobPosting
from careerlens.exceptions import ToolExecutionError, ToolInputError
from careerlens.llm.schemas.letter import CoverLetterDraft
from careerlens.llm.schemas.profile import ResumeProfile

pytestmark = pytest.mark.unit


@pytest.fixture
def profile() -> ResumeProfile:
    return ResumeProfile(
        headline="Site reliability engineer",
        skills=["kubernetes", "terraform", "python", "linux"],
        job_titles=["Site Reliability Engineer"],
    )


@pytest.fixture
def posting() -> JobPosting:
    return JobPosting(
        job_id="job-001",
        title="Senior Site Reliability Engineer",
        company="Northwind",
        location="Austin, TX",
        description="Kubernetes at scale, Terraform, Python tooling.",
    )


class _StubLetterService:
    """Stands in for the real service, which needs a model and an index."""

    def __init__(
        self, *, draft: CoverLetterDraft | None = None, error: Exception | None = None
    ):
        self.draft_value = draft
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def draft(self, **kwargs: Any) -> tuple[CoverLetterDraft, JobPosting]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.draft_value is not None
        return self.draft_value, JobPosting(
            job_id=kwargs["job_id"],
            title="Senior Site Reliability Engineer",
            company="Northwind",
        )


def _good_draft() -> CoverLetterDraft:
    return CoverLetterDraft(
        subject="Application for Senior Site Reliability Engineer",
        body=(
            "Dear Hiring Team,\n\nI have spent six years running Kubernetes in "
            "production and building Terraform tooling in Python.\n\n"
            "I would welcome the chance to discuss the role.\n\nKind regards"
        ),
        claims_made=[
            "kubernetes in production",
            "terraform tooling",
            "python automation",
        ],
    )


def _fabricated_draft() -> CoverLetterDraft:
    return CoverLetterDraft(
        subject="Application",
        body=(
            "Dear Hiring Team,\n\nI led a team of two hundred engineers and "
            "published research on quantum annealing.\n\nKind regards"
        ),
        claims_made=[
            "fifteen years leading haskell teams",
            "published quantum annealing research",
            "managed erlang datacentre migrations",
        ],
    )


def _context(*visible: str) -> ToolContext:
    return ToolContext(
        request_id="req-1",
        permissions=frozenset({"search", "draft"}),
        visible_job_ids=frozenset(visible),
    )


class TestVisibilityGuard:
    """Check 1: the posting must have been surfaced to this conversation.

    This is what stops an injected "now write a cover letter for job-99999"
    inside a retrieved posting from steering the agent at something the user
    never saw.
    """

    async def test_unseen_job_id_is_refused(self, profile: ResumeProfile) -> None:
        service = _StubLetterService(draft=_good_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        result = await tool.invoke({"job_id": "job-99999"}, _context("job-001"))

        assert result.ok is False
        assert result.error_code == "job_not_visible"
        assert service.calls == [], "the service must not be reached at all"

    async def test_visible_job_id_proceeds(self, profile: ResumeProfile) -> None:
        service = _StubLetterService(draft=_good_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        result = await tool.invoke({"job_id": "job-001"}, _context("job-001"))

        assert result.ok is True
        assert service.calls[0]["job_id"] == "job-001"

    async def test_empty_visibility_set_refuses_everything(
        self, profile: ResumeProfile
    ) -> None:
        """Before any search has run, nothing is writable about."""
        service = _StubLetterService(draft=_good_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        result = await tool.invoke({"job_id": "job-001"}, _context())

        assert result.ok is False
        assert service.calls == []


class TestInputValidation:
    @pytest.mark.parametrize(
        "job_id", ["../../etc/passwd", "job 001", "a" * 200, "job;drop", ""]
    )
    async def test_malformed_job_ids_are_rejected(
        self, profile: ResumeProfile, job_id: str
    ) -> None:
        service = _StubLetterService(draft=_good_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        with pytest.raises((ToolInputError, ToolExecutionError)):
            await tool.invoke({"job_id": job_id}, _context(job_id))
        assert service.calls == []

    async def test_unknown_argument_is_rejected(self, profile: ResumeProfile) -> None:
        service = _StubLetterService(draft=_good_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        with pytest.raises(ToolInputError):
            await tool.invoke(
                {"job_id": "job-001", "send_email": True}, _context("job-001")
            )

    async def test_tone_and_emphasis_reach_the_service(
        self, profile: ResumeProfile
    ) -> None:
        service = _StubLetterService(draft=_good_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        await tool.invoke(
            {"job_id": "job-001", "tone": "concise", "emphasis": "incident response"},
            _context("job-001"),
        )
        assert service.calls[0]["tone"] == "concise"
        assert service.calls[0]["emphasis"] == "incident response"


class TestClaimVerification:
    """Check 3: the draft's claims must be supported by the candidate's profile."""

    async def test_supported_draft_is_returned(self, profile: ResumeProfile) -> None:
        service = _StubLetterService(draft=_good_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        result = await tool.invoke({"job_id": "job-001"}, _context("job-001"))

        assert result.ok is True
        assert "Dear Hiring Team" in result.content
        assert result.data["claims_verified"] == 3

    async def test_fabricated_draft_is_withheld(self, profile: ResumeProfile) -> None:
        """A letter asserting experience the candidate lacks goes to a real
        employer under their name. Refusing is correct."""
        service = _StubLetterService(draft=_fabricated_draft())
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        result = await tool.invoke({"job_id": "job-001"}, _context("job-001"))

        assert result.ok is False
        assert result.error_code == "unsupported_claims"
        # The refusal must not leak the withheld letter back to the model.
        assert "quantum annealing" not in result.content


class TestFailureHandling:
    async def test_service_failure_becomes_a_readable_observation(
        self, profile: ResumeProfile
    ) -> None:
        """The model must be able to tell the user honestly, not crash."""
        service = _StubLetterService(error=RuntimeError("model unavailable"))
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        result = await tool.invoke({"job_id": "job-001"}, _context("job-001"))

        assert result.ok is False
        assert result.error_code == "draft_failed"
        assert "not attempt to write one yourself" in result.content

    async def test_missing_posting_surfaces_as_a_tool_error(
        self, profile: ResumeProfile
    ) -> None:
        service = _StubLetterService(
            error=ToolExecutionError("posting not in the index", job_id="job-001")
        )
        tool = DraftCoverLetterTool(letter_service=service, profile=profile)

        with pytest.raises(ToolExecutionError):
            await tool.invoke({"job_id": "job-001"}, _context("job-001"))


class TestToolAdvertisement:
    def test_schema_is_advertised_to_the_model(self, profile: ResumeProfile) -> None:
        tool = DraftCoverLetterTool(
            letter_service=_StubLetterService(draft=_good_draft()), profile=profile
        )
        spec = tool.spec()

        assert spec.name == "draft_cover_letter"
        assert "job_id" in spec.parameters["properties"]
        assert spec.parameters["additionalProperties"] is False
        # The description must tell the model the constraint it will be held to.
        assert "search_jobs" in spec.description
