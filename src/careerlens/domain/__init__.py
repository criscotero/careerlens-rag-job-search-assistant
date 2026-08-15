"""Domain types and deterministic rules.

This package has no I/O and no dependency on the LLM, the vector store, or the
web framework. Everything here is a value object or a pure function, which is
what makes the match explanations reproducible and unit-testable.
"""

from careerlens.domain.models import (
    Citation,
    EmploymentType,
    JobChunk,
    JobPosting,
    MatchExplanation,
    RetrievedChunk,
    RetrievedJob,
    Seniority,
    WorkMode,
)
from careerlens.domain.services import (
    explain_match,
    normalise_employment_type,
    normalise_seniority,
    seniority_gap,
    skill_overlap,
)

__all__ = [
    "Citation",
    "EmploymentType",
    "JobChunk",
    "JobPosting",
    "MatchExplanation",
    "RetrievedChunk",
    "RetrievedJob",
    "Seniority",
    "WorkMode",
    "explain_match",
    "normalise_employment_type",
    "normalise_seniority",
    "seniority_gap",
    "skill_overlap",
]
