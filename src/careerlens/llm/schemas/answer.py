"""The grounded answer contract.

Every recommendation the model makes must name the `job_id` it came from. That
turns hallucination detection from a judgement call into a set-membership test:
`security/policies.py` checks each cited id against the set that was actually
retrieved for this request, and an answer citing anything else is refused.

This is why the answer is a schema rather than prose. Free text can *mention* a
company that was never retrieved and nothing in the system would notice.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

_MAX_RECOMMENDATIONS = 8


class JobRecommendation(BaseModel):
    """One posting the model is putting forward, tied to its source."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(
        description=(
            "The job_id of the posting, copied exactly from the JOB POSTINGS "
            "block. Never invent one; never modify one."
        ),
    )
    why_it_fits: str = Field(
        max_length=600,
        description=(
            "Why this posting suits the candidate, citing only facts present in "
            "the posting text and the candidate profile."
        ),
    )
    concerns: str = Field(
        default="",
        max_length=400,
        description=(
            "Honest gaps or mismatches: missing requirements, seniority "
            "distance, location conflict. Empty string if there are none."
        ),
    )

    @field_validator("job_id")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("job_id must not be empty")
        return cleaned


class GroundedAnswer(BaseModel):
    """A complete answer to one job-search turn."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        max_length=4000,
        description=(
            "The reply to the user, in markdown. Reference postings by title and "
            "company. Do not fabricate postings, salaries, or requirements."
        ),
    )
    recommendations: list[JobRecommendation] = Field(
        default_factory=list,
        description=(
            "The postings referenced in the answer, best first. Empty when no "
            "retrieved posting is a genuine match -- say so rather than padding."
        ),
    )
    followup_question: str = Field(
        default="",
        max_length=200,
        description=("One question that would most improve the next search, or empty."),
    )
    insufficient_context: bool = Field(
        default=False,
        description=(
            "True when the retrieved postings do not support a useful answer. "
            "Set this instead of guessing."
        ),
    )

    @field_validator("recommendations")
    @classmethod
    def _dedupe(cls, values: list[JobRecommendation]) -> list[JobRecommendation]:
        """Drop repeated job_ids, keeping the first (highest-ranked) mention."""
        seen: set[str] = set()
        unique: list[JobRecommendation] = []
        for item in values:
            if item.job_id not in seen:
                seen.add(item.job_id)
                unique.append(item)
        return unique[:_MAX_RECOMMENDATIONS]

    @property
    def cited_job_ids(self) -> set[str]:
        return {rec.job_id for rec in self.recommendations}
