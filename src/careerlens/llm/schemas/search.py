"""Structured query understanding.

The model's job here is narrow and genuinely linguistic: turn "any senior
backend roles in Berlin or remote, not contract work" into filters. It does not
*apply* the filters -- `retrieval/retriever.py` does that deterministically. The
model proposes; code disposes.

Splitting it this way means an extraction mistake degrades results but cannot
produce an unfiltered or wrongly-authorised query, and the filter logic itself
is unit-tested without any model in the loop.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from careerlens.domain.models import EmploymentType, Seniority, WorkMode

_MAX_KEYWORDS = 12


class SearchIntent(BaseModel):
    """Filters and search terms extracted from one user message."""

    model_config = ConfigDict(extra="forbid")

    search_query: str = Field(
        default="",
        max_length=400,
        description=(
            "The user's information need as a search query: role, technologies, "
            "domain. Strip conversational framing and constraints that are "
            "captured by the filter fields below."
        ),
    )
    keywords: list[str] = Field(
        default_factory=list,
        description=(
            "Specific terms that must carry weight in lexical search: "
            "technologies, certifications, company names. Lowercase."
        ),
    )
    seniority: Seniority | None = Field(
        default=None,
        description=(
            "Only when the user explicitly asks for a level. Null otherwise -- "
            "do not infer it from the resume here."
        ),
    )
    employment_type: EmploymentType | None = Field(
        default=None,
        description="Only when explicitly requested (e.g. 'contract only').",
    )
    work_mode: WorkMode | None = Field(
        default=None,
        description="Only when explicitly requested (e.g. 'remote only').",
    )
    locations: list[str] = Field(
        default_factory=list,
        description="Places the user explicitly named. Empty if none.",
    )
    wants_cover_letter: bool = Field(
        default=False,
        description="True if the user asked for a cover letter to be written.",
    )
    is_job_search: bool = Field(
        default=True,
        description=(
            "False when the message is general career conversation that needs "
            "no job postings (e.g. 'how should I negotiate salary?'). This "
            "decides whether retrieval runs at all."
        ),
    )

    @field_validator("keywords", "locations")
    @classmethod
    def _clean(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for value in values:
            item = value.strip()
            key = item.lower()
            if item and key not in seen:
                seen.add(key)
                cleaned.append(item)
        return cleaned[:_MAX_KEYWORDS]
