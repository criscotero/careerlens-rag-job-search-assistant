"""Structured resume profile.

This schema replaced a free-text "recruiter-style summary". That change is the
single highest-leverage one in the retrieval pipeline: the old summary was a
paragraph of prose that got concatenated onto every search query, which diluted
the query embedding with generic recruiter language ("results-driven",
"cross-functional") and made metadata filtering impossible.

A typed profile instead gives us:

* a compact skill list to build a focused retrieval query from;
* a normalised seniority we can filter and score on deterministically;
* location and work-mode preferences that become metadata filters;
* something we can show the user and let them correct.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from careerlens.domain.models import Seniority, WorkMode

_MAX_SKILLS = 25
_MAX_TITLES = 6


class ResumeProfile(BaseModel):
    """What the model is allowed to conclude from a resume."""

    model_config = ConfigDict(extra="forbid")

    headline: str = Field(
        default="",
        max_length=160,
        description=(
            "One factual sentence describing the candidate, e.g. "
            "'Backend engineer with 5 years in Python and distributed systems'. "
            "No adjectives of praise."
        ),
    )
    skills: list[str] = Field(
        default_factory=list,
        description=(
            "Concrete, checkable technologies, tools, languages and methods "
            "named in the resume. Lowercase. No soft skills, no adjectives. "
            "Most important first."
        ),
    )
    job_titles: list[str] = Field(
        default_factory=list,
        description="Role titles the candidate has held or is qualified for.",
    )
    domains: list[str] = Field(
        default_factory=list,
        description="Industries or problem domains, e.g. 'fintech', 'healthcare'.",
    )
    years_experience: float | None = Field(
        default=None,
        ge=0,
        le=60,
        description=(
            "Total professional years. Null if the resume does not state or "
            "clearly imply it. Do not guess from graduation dates."
        ),
    )
    seniority: Seniority = Field(
        default=Seniority.UNKNOWN,
        description="Seniority implied by titles and years of experience.",
    )
    preferred_locations: list[str] = Field(
        default_factory=list,
        description="Locations named as current or desired. Empty if unstated.",
    )
    work_mode: WorkMode = Field(
        default=WorkMode.UNKNOWN,
        description="Stated work-mode preference. 'unknown' if not stated.",
    )

    @field_validator("skills", "job_titles", "domains", "preferred_locations")
    @classmethod
    def _clean_list(cls, values: list[str]) -> list[str]:
        """Deduplicate case-insensitively, drop blanks, preserve order."""
        seen: set[str] = set()
        cleaned: list[str] = []
        for value in values:
            item = value.strip()
            key = item.lower()
            if item and key not in seen:
                seen.add(key)
                cleaned.append(item)
        return cleaned

    @field_validator("skills")
    @classmethod
    def _cap_skills(cls, values: list[str]) -> list[str]:
        """Bound the list.

        A resume that yields 80 "skills" is one where the model listed every
        noun. Truncating keeps the retrieval query focused and the prompt small;
        the schema description already asks for most-important-first.
        """
        return values[:_MAX_SKILLS]

    @field_validator("job_titles")
    @classmethod
    def _cap_titles(cls, values: list[str]) -> list[str]:
        return values[:_MAX_TITLES]

    # ------------------------------------------------------------------ #
    def is_empty(self) -> bool:
        """True when extraction produced nothing usable.

        Callers degrade to keyword-only retrieval rather than building a query
        out of an empty profile.
        """
        return not (self.skills or self.job_titles or self.headline)

    def retrieval_text(self, *, max_skills: int = 12) -> str:
        """The profile rendered as a dense retrieval query.

        Titles first, then skills: a posting's title and requirements carry the
        signal, and putting the highest-value terms first matters because the
        embedding model truncates at 256 word pieces. The headline is
        deliberately excluded -- it is prose written for a human reader and it
        is what made the old summary-based query so noisy.
        """
        parts: list[str] = []
        if self.job_titles:
            parts.append(" ".join(self.job_titles[:3]))
        if self.skills:
            parts.append(" ".join(self.skills[:max_skills]))
        if self.domains:
            parts.append(" ".join(self.domains[:3]))
        return " ".join(parts).strip()

    def summary_line(self) -> str:
        """Compact, human-checkable rendering for prompts and the UI."""
        bits: list[str] = []
        if self.headline:
            bits.append(self.headline)
        if self.years_experience is not None:
            bits.append(f"{self.years_experience:g} years experience")
        if self.seniority is not Seniority.UNKNOWN:
            bits.append(f"seniority: {self.seniority}")
        if self.skills:
            bits.append("key skills: " + ", ".join(self.skills[:10]))
        return " | ".join(bits)
