"""Resume and profile contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from careerlens.api.schemas.common import UsageInfo
from careerlens.domain.models import Seniority, WorkMode
from careerlens.llm.schemas.profile import ResumeProfile


class ResumeTextRequest(BaseModel):
    """Submit an already-extracted resume as text.

    Offered alongside PDF upload because it is the path integrators actually
    want, and because it lets the API be exercised end to end without a binary
    fixture.
    """

    model_config = ConfigDict(extra="forbid")

    resume_text: str = Field(min_length=50, max_length=50_000)
    session_id: str | None = Field(
        default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"
    )


class ProfileResponse(BaseModel):
    """The extracted profile, returned so the user can see and correct it.

    Showing the extraction back to the user is a deliberate design choice: it is
    the only point where a person can catch a bad extraction before it silently
    degrades every subsequent search.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str
    headline: str = ""
    skills: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    years_experience: float | None = None
    seniority: Seniority = Seniority.UNKNOWN
    preferred_locations: list[str] = Field(default_factory=list)
    work_mode: WorkMode = WorkMode.UNKNOWN

    usage: UsageInfo = Field(default_factory=UsageInfo)
    request_id: str = ""

    @classmethod
    def from_domain(
        cls,
        profile: ResumeProfile,
        *,
        session_id: str,
        usage: UsageInfo,
        request_id: str,
    ) -> ProfileResponse:
        return cls(
            session_id=session_id,
            headline=profile.headline,
            skills=profile.skills,
            job_titles=profile.job_titles,
            domains=profile.domains,
            years_experience=profile.years_experience,
            seniority=profile.seniority,
            preferred_locations=profile.preferred_locations,
            work_mode=profile.work_mode,
            usage=usage,
            request_id=request_id,
        )
