"""Typed contracts for everything the model produces.

No code in this application parses model prose. Every model call that feeds a
decision returns one of these schemas, validated before it reaches business
logic. The schemas are also the prompt: `structured_output` derives the JSON
Schema sent to the provider directly from them, so the contract cannot drift
from the documentation of the contract.
"""

from careerlens.llm.schemas.answer import GroundedAnswer, JobRecommendation
from careerlens.llm.schemas.letter import CoverLetterDraft
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.llm.schemas.search import SearchIntent

__all__ = [
    "CoverLetterDraft",
    "GroundedAnswer",
    "JobRecommendation",
    "ResumeProfile",
    "SearchIntent",
]
