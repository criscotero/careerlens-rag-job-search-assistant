"""Schema for LLM-as-judge output.

Kept alongside the other model contracts rather than in `evaluation/` because it
is a model output like any other, and it goes through the same
`generate_structured` path -- which means judge failures are as visible and as
diagnosable as request-path failures.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AnswerJudgement(BaseModel):
    """Rubric scores for one generated answer."""

    model_config = ConfigDict(extra="forbid")

    groundedness: int = Field(
        ge=1, le=5, description="Is every claim supported by the provided context?"
    )
    correctness: int = Field(
        ge=1, le=5, description="Does it answer the question, and is it true?"
    )
    relevance: int = Field(
        ge=1, le=5, description="Are the recommended postings plausible matches?"
    )
    completeness: int = Field(
        ge=1, le=5, description="Does it cover the expected behaviour?"
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description=(
            "Claims in the answer with no support in the context. Empty when "
            "groundedness is 5."
        ),
    )
    rationale: str = Field(
        default="",
        max_length=800,
        description="Two or three sentences justifying the scores.",
    )

    @property
    def mean_score(self) -> float:
        return (
            self.groundedness + self.correctness + self.relevance + self.completeness
        ) / 4

    def as_row(self) -> dict[str, float | int | str]:
        return {
            "groundedness": self.groundedness,
            "correctness": self.correctness,
            "relevance": self.relevance,
            "completeness": self.completeness,
            "mean": round(self.mean_score, 3),
            "unsupported_claim_count": len(self.unsupported_claims),
        }
