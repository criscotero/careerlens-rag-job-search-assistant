"""Resume text -> validated `ResumeProfile`."""

from __future__ import annotations

from typing import Any

from careerlens.exceptions import LLMError, StructuredOutputError, ValidationError
from careerlens.llm.client import LLMRequest
from careerlens.llm.prompts import get_registry
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.llm.structured_output import generate_structured
from careerlens.observability import get_logger, span
from careerlens.security.sanitization import sanitize_untrusted
from careerlens.security.validation import validate_resume_text

log = get_logger(__name__)


class ProfileService:
    """Extracts a structured profile from a resume.

    Extraction happens once per session and the result is cached on the
    conversation. It is a model call over the largest input in the system, so
    doing it per turn would be the single most expensive mistake available --
    which is what the previous implementation did, re-summarising the resume on
    every `JobsFinderAssistant` construction.
    """

    def __init__(self, *, client: Any, max_resume_chars: int = 20_000) -> None:
        self._client = client
        self._max_chars = max_resume_chars
        self._prompts = get_registry()

    async def extract(
        self, resume_text: str, *, budget: RequestBudget
    ) -> ResumeProfile:
        """Extract a profile, or raise `ValidationError` / `LLMError`.

        The resume is validated, truncated and sanitised before it reaches the
        prompt. Sanitisation matters here even though the resume is the user's
        own document: it is still untrusted input to *our* prompt, and a resume
        crafted to inflate its own extracted skills is a plausible abuse of a
        job-matching system.
        """
        cleaned = validate_resume_text(resume_text, max_chars=self._max_chars)
        safe = sanitize_untrusted(cleaned)
        if not safe.strip():
            raise ValidationError("Resume contained no usable text after cleaning")

        prompt = self._prompts.render("resume_extraction", resume_text=safe)
        request = LLMRequest(
            messages=prompt.messages,
            role=prompt.role,
            temperature=prompt.temperature or 0.0,
            max_output_tokens=prompt.max_output_tokens,
            prompt_name=prompt.name,
            prompt_version=prompt.version,
        )

        with span("profile.extract", resume_chars=len(safe)) as active:
            profile, response = await generate_structured(
                self._client, request, ResumeProfile, budget=budget
            )
            active.set(
                skills=len(profile.skills),
                seniority=str(profile.seniority),
                **response.as_log_fields(),
            )

        if profile.is_empty():
            # Valid JSON, no usable content. Almost always a resume that
            # extracted as layout noise. Better to say so than to run every
            # subsequent search against an empty profile.
            raise ValidationError(
                "No usable profile could be extracted from this resume",
                hint="The document may be a scan or contain mostly formatting.",
            )

        log.info(
            "profile.extracted",
            skills=len(profile.skills),
            titles=len(profile.job_titles),
            seniority=str(profile.seniority),
            years=profile.years_experience,
        )
        return profile

    async def extract_or_none(
        self, resume_text: str, *, budget: RequestBudget
    ) -> ResumeProfile | None:
        """Extract, returning None instead of raising.

        Used where a profile improves results but is not required: job search
        works without one, just with weaker ranking.
        """
        try:
            return await self.extract(resume_text, budget=budget)
        except (ValidationError, LLMError, StructuredOutputError) as exc:
            log.warning(
                "profile.extraction_failed",
                error_code=getattr(exc, "error_code", "unknown"),
            )
            return None
