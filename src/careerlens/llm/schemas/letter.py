"""Cover-letter drafting contract.

Structured rather than free prose for two reasons. First, the caller needs the
parts separately (subject line for an email field, body for a text area).
Second, `claims_made` forces the model to enumerate the factual assertions it
put in the letter, which is what makes them checkable: the application verifies
each claim's supporting skill actually appears in the candidate's profile before
showing the draft.

A cover letter that invents experience is the highest-harm output this system
can produce -- it goes to a real employer under the user's name.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

_MAX_CLAIMS = 10


class CoverLetterDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(
        max_length=140,
        description="Email subject line naming the role and the company.",
    )
    body: str = Field(
        max_length=3000,
        description=(
            "The letter body. 200-320 words, three or four short paragraphs, "
            "specific to this posting. No placeholders such as [Your Name] and "
            "no invented employers, dates, or metrics."
        ),
    )
    claims_made: list[str] = Field(
        default_factory=list,
        description=(
            "Each factual claim about the candidate that the body asserts, one "
            "per item, phrased as the underlying skill or experience. These are "
            "verified against the candidate profile before the draft is shown."
        ),
    )
    tone: str = Field(
        default="professional",
        description="One of: professional, enthusiastic, concise, formal.",
    )

    @field_validator("claims_made")
    @classmethod
    def _clean(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values if v.strip()]
        return cleaned[:_MAX_CLAIMS]

    @field_validator("body")
    @classmethod
    def _reject_placeholders(cls, value: str) -> str:
        """Refuse the classic template artefacts.

        A deterministic check, because a letter containing "[Company Name]"
        is unambiguously unusable and the model apologising for it after the
        fact costs another round trip.
        """
        lowered = value.lower()
        markers = ("[your name]", "[company", "[position", "[insert", "xxxx")
        found = [m for m in markers if m in lowered]
        if found:
            raise ValueError(f"letter body contains unfilled placeholders: {found}")
        return value

    def word_count(self) -> int:
        return len(self.body.split())
