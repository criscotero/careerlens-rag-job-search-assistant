"""Core domain entities.

`JobPosting` is the unit users care about; `JobChunk` is the unit the index
stores. Keeping them distinct is what lets retrieval return *postings* ranked by
their best chunk instead of returning six fragments of the same listing.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Seniority(StrEnum):
    """Normalised seniority ladder.

    Ordered, so `seniority_gap` can measure distance rather than just equality.
    """

    INTERNSHIP = "internship"
    ENTRY = "entry"
    ASSOCIATE = "associate"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    DIRECTOR = "director"
    EXECUTIVE = "executive"
    UNKNOWN = "unknown"

    @property
    def rank(self) -> int:
        """Position on the ladder; UNKNOWN sorts as mid to avoid over-penalising."""
        return _SENIORITY_RANK[self]


_SENIORITY_RANK: dict[Seniority, int] = {
    Seniority.INTERNSHIP: 0,
    Seniority.ENTRY: 1,
    Seniority.ASSOCIATE: 2,
    Seniority.MID: 3,
    Seniority.SENIOR: 4,
    Seniority.LEAD: 5,
    Seniority.DIRECTOR: 6,
    Seniority.EXECUTIVE: 7,
    Seniority.UNKNOWN: 3,
}


class EmploymentType(StrEnum):
    FULL_TIME = "full_time"
    PART_TIME = "part_time"
    CONTRACT = "contract"
    TEMPORARY = "temporary"
    INTERNSHIP = "internship"
    VOLUNTEER = "volunteer"
    OTHER = "other"
    UNKNOWN = "unknown"


class WorkMode(StrEnum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNKNOWN = "unknown"


class JobPosting(BaseModel):
    """A single job posting, after cleaning and normalisation.

    `job_id` is derived from the source record and is stable across re-ingests,
    which is what makes ingestion idempotent and citations durable.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str = Field(min_length=1)
    title: str
    company: str
    location: str = ""
    description: str = ""
    url: str = ""

    seniority: Seniority = Seniority.UNKNOWN
    employment_type: EmploymentType = EmploymentType.UNKNOWN
    work_mode: WorkMode = WorkMode.UNKNOWN

    industry: str = ""
    job_function: str = ""
    posted_date: str = ""
    salary_low: float | None = None
    salary_high: float | None = None

    @property
    def label(self) -> str:
        """Short human label used in prompts, logs, and citations."""
        where = f" ({self.location})" if self.location else ""
        return f"{self.title} at {self.company}{where}"

    def as_metadata(self) -> dict[str, str | int | float | bool]:
        """Flat metadata for the vector store.

        Chroma only accepts scalars, and filters can only be built over fields
        that are stored here, so this is deliberately the full filterable
        surface rather than a convenience subset.
        """
        metadata: dict[str, str | int | float | bool] = {
            "job_id": self.job_id,
            "title": self.title,
            "company": self.company,
            "location": self.location,
            "url": self.url,
            "seniority": str(self.seniority),
            "employment_type": str(self.employment_type),
            "work_mode": str(self.work_mode),
            "industry": self.industry,
            "job_function": self.job_function,
            "posted_date": self.posted_date,
        }
        if self.salary_low is not None:
            metadata["salary_low"] = self.salary_low
        if self.salary_high is not None:
            metadata["salary_high"] = self.salary_high
        return metadata


class JobChunk(BaseModel):
    """A retrievable slice of a posting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)
    #: 0-based position of this chunk within its posting.
    ordinal: int = Field(ge=0)
    text: str
    posting: JobPosting

    @property
    def char_count(self) -> int:
        return len(self.text)


class RetrievedChunk(BaseModel):
    """A chunk plus the scores that got it here.

    Both raw scores are kept alongside the fused one because the retrieval
    evaluation reports dense-only and lexical-only baselines from the same run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    job_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    score: float = 0.0
    dense_rank: int | None = None
    lexical_rank: int | None = None
    dense_score: float | None = None
    lexical_score: float | None = None


class MatchExplanation(BaseModel):
    """Why a posting was surfaced, computed in code rather than by the model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    matched_skills: tuple[str, ...] = ()
    missing_skills: tuple[str, ...] = ()
    skill_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    seniority_delta: int = 0
    seniority_fit: str = "unknown"
    location_match: bool | None = None

    def summary(self) -> str:
        """One-line rendering used in prompts and API responses."""
        parts: list[str] = [f"skill coverage {self.skill_coverage:.0%}"]
        if self.matched_skills:
            parts.append("matches " + ", ".join(self.matched_skills[:5]))
        if self.missing_skills:
            parts.append("gaps: " + ", ".join(self.missing_skills[:3]))
        parts.append(f"seniority {self.seniority_fit}")
        return "; ".join(parts)


class RetrievedJob(BaseModel):
    """A posting consolidated from its retrieved chunks.

    This is the unit handed to the generator and returned to API clients.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    posting: JobPosting
    chunks: tuple[RetrievedChunk, ...]
    score: float = 0.0
    #: Rank in the final ordering, 1-based. Assigned after reranking.
    rank: int = 0
    explanation: MatchExplanation | None = None

    @property
    def job_id(self) -> str:
        return self.posting.job_id

    @property
    def excerpt(self) -> str:
        """The retrieved text, in document order, deduplicated."""
        seen: set[str] = set()
        ordered: list[str] = []
        for chunk in sorted(self.chunks, key=lambda c: c.chunk_id):
            body = chunk.text.strip()
            if body and body not in seen:
                seen.add(body)
                ordered.append(body)
        return "\n...\n".join(ordered)

    def with_rank(self, rank: int) -> Self:
        return self.model_copy(update={"rank": rank})


class Citation(BaseModel):
    """A resolved reference from a generated answer back to a posting.

    Answers are only shown once every citation they contain resolves to a
    posting that was actually retrieved for that request.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: str
    title: str
    company: str
    url: str = ""
    rank: int = 0

    @field_validator("job_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("citation job_id must not be empty")
        return value.strip()

    @classmethod
    def from_job(cls, job: RetrievedJob) -> Citation:
        return cls(
            job_id=job.job_id,
            title=job.posting.title,
            company=job.posting.company,
            url=job.posting.url,
            rank=job.rank,
        )
