"""Search and chat contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from careerlens.api.schemas.common import UsageInfo
from careerlens.domain.models import Citation, RetrievedJob, Seniority, WorkMode


class SearchRequest(BaseModel):
    """Pure retrieval: no model call, no generated prose.

    Exposed separately from `/chat` because it is genuinely useful on its own --
    it is deterministic, fast, free, and it is the endpoint the retrieval
    evaluation exercises.
    """

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    remote_only: bool = False
    seniority: Seniority | None = None
    #: Skills to bias ranking, when the caller has no resume on file.
    skills: list[str] = Field(default_factory=list, max_length=25)


class JobResult(BaseModel):
    """One posting in a search response."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    title: str
    company: str
    location: str = ""
    url: str = ""
    seniority: Seniority = Seniority.UNKNOWN
    work_mode: WorkMode = WorkMode.UNKNOWN
    excerpt: str = ""
    score: float = 0.0
    rank: int = 0
    #: Deterministic match explanation, present when the caller supplied skills.
    match_summary: str = ""

    @classmethod
    def from_domain(cls, job: RetrievedJob, *, excerpt_chars: int = 600) -> JobResult:
        return cls(
            job_id=job.job_id,
            title=job.posting.title,
            company=job.posting.company,
            location=job.posting.location,
            url=job.posting.url,
            seniority=job.posting.seniority,
            work_mode=job.posting.work_mode,
            excerpt=job.excerpt[:excerpt_chars],
            score=round(job.score, 6),
            rank=job.rank,
            match_summary=job.explanation.summary() if job.explanation else "",
        )


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    results: list[JobResult]
    total: int
    latency_ms: float = 0.0
    filters_relaxed: bool = Field(
        default=False,
        description=(
            "True when no posting matched the requested filters and the search "
            "was repeated without them."
        ),
    )


class ChatRequest(BaseModel):
    """One conversational turn."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description=(
            "Conversation identifier. A new one is generated when omitted; "
            "reuse it to keep context across turns."
        ),
    )


class CitationOut(BaseModel):
    """A verified reference from the answer to a retrieved posting."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    title: str
    company: str
    url: str = ""
    rank: int = 0

    @classmethod
    def from_domain(cls, citation: Citation) -> CitationOut:
        return cls(
            job_id=citation.job_id,
            title=citation.title,
            company=citation.company,
            url=citation.url,
            rank=citation.rank,
        )


class RecommendationOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    why_it_fits: str
    concerns: str = ""


class ChatResponse(BaseModel):
    """The answer plus the metadata needed to trust and account for it."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    session_id: str
    citations: list[CitationOut] = Field(default_factory=list)
    recommendations: list[RecommendationOut] = Field(default_factory=list)
    followup_question: str = ""

    #: Which execution path served this turn: workflow, agent, or chat.
    strategy: str = "workflow"
    #: False when the answer was withheld or replaced because a citation did not
    #: resolve to a retrieved posting. Exposed rather than hidden: a client
    #: integrating with this should be able to see when a guardrail fired.
    grounded: bool = True
    #: True when a component failed and a reduced answer was served.
    degraded: bool = False
    insufficient_context: bool = False

    usage: UsageInfo = Field(default_factory=UsageInfo)
    request_id: str = ""
