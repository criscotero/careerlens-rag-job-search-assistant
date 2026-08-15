"""Cover-letter contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from careerlens.api.schemas.common import UsageInfo


class CoverLetterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.:-]+$",
        description="A job_id returned by /v1/search or /v1/chat.",
    )
    session_id: str = Field(
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description=(
            "Required: the letter is written from the profile stored on this "
            "session. Submit a resume first."
        ),
    )
    tone: str = Field(default="professional", max_length=32)
    emphasis: str = Field(default="", max_length=200)


class CoverLetterResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    job_title: str
    company: str
    subject: str
    body: str
    word_count: int = 0

    #: Claims the draft asserted and how many were verified against the
    #: candidate's profile. Surfaced so the user knows the letter was checked --
    #: and, when the numbers differ, which parts to review before sending.
    claims_made: list[str] = Field(default_factory=list)
    claims_verified: int = 0

    usage: UsageInfo = Field(default_factory=UsageInfo)
    request_id: str = ""
