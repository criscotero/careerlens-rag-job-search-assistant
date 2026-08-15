"""Cover-letter drafting."""

from __future__ import annotations

from typing import Any

from careerlens.domain.models import JobPosting
from careerlens.exceptions import ToolExecutionError
from careerlens.llm.client import LLMRequest
from careerlens.llm.prompts import get_registry
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.schemas.letter import CoverLetterDraft
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.llm.structured_output import generate_structured
from careerlens.observability import get_logger, span
from careerlens.retrieval.retriever import HybridRetriever, fetch_posting
from careerlens.security.sanitization import sanitize_untrusted

log = get_logger(__name__)

#: Characters of the posting shown to the drafting model. A letter needs the
#: role, the requirements, and the company's framing -- all of which are in the
#: first part of a posting. Beyond this it is benefits boilerplate and equal-
#: opportunity statements, which cost tokens and add nothing to the draft.
MAX_JOB_DESCRIPTION_CHARS = 3_000


class LetterService:
    """Drafts a cover letter for one posting."""

    def __init__(
        self,
        *,
        client: Any,
        retriever: HybridRetriever,
    ) -> None:
        self._client = client
        self._retriever = retriever
        self._prompts = get_registry()

    async def draft(
        self,
        *,
        job_id: str,
        profile: ResumeProfile,
        tone: str = "professional",
        emphasis: str = "",
        budget: RequestBudget | None = None,
    ) -> tuple[CoverLetterDraft, JobPosting]:
        """Draft a letter for `job_id`.

        The posting is fetched from the index by id rather than taken from
        anything the model passed in: the model supplies *which* posting, never
        *what it says*. Otherwise an injected instruction could feed fabricated
        requirements into a letter the user sends to a real employer.
        """
        posting = self._fetch_posting(job_id)
        if posting is None:
            raise ToolExecutionError(
                "The requested posting is not in the index",
                job_id=job_id,
            )

        description = sanitize_untrusted(
            posting.description[:MAX_JOB_DESCRIPTION_CHARS]
            or f"{posting.title} at {posting.company}"
        )
        skills = ", ".join(profile.skills[:20]) or "(none listed)"
        if emphasis:
            skills = f"{skills}\n\nThe candidate asked to emphasise: {emphasis}"

        prompt = self._prompts.render(
            "cover_letter",
            profile_summary=profile.summary_line(),
            candidate_skills=skills,
            job_title=posting.title,
            job_company=posting.company,
            job_description=description,
        )
        request = LLMRequest(
            messages=prompt.messages,
            role=prompt.role,
            # Drafting is the one place the system runs above greedy decoding;
            # see the cover_letter prompt's notes.
            temperature=prompt.temperature if prompt.temperature is not None else 0.3,
            max_output_tokens=prompt.max_output_tokens,
            prompt_name=prompt.name,
            prompt_version=prompt.version,
            metadata={"tone": tone},
        )

        with span("letter.draft", job_id=job_id) as active:
            draft, response = await generate_structured(
                self._client, request, CoverLetterDraft, budget=budget
            )
            active.set(
                word_count=draft.word_count(),
                claims=len(draft.claims_made),
                **response.as_log_fields(),
            )

        log.info(
            "letter.drafted",
            job_id=job_id,
            word_count=draft.word_count(),
            claims=len(draft.claims_made),
        )
        return draft, posting

    def _fetch_posting(self, job_id: str) -> JobPosting | None:
        """Look up a posting by id.

        A key lookup against the index, not a similarity search -- see
        `retrieval.retriever.fetch_posting` for why that distinction mattered.
        """
        return fetch_posting(self._retriever.index, job_id)
