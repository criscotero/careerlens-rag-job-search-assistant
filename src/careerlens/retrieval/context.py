"""Building the retrieved-context block.

Three responsibilities, all of which used to be missing:

**Citability.** Every posting is rendered with its `job_id` on its own line, in a
fixed format. That is what the generator copies into `recommendations[].job_id`
and what `security/policies.py` checks the answer against. Without a stable,
visible id there is nothing to verify a citation against.

**Budget.** The block is capped by character budget, in rank order. The previous
implementation concatenated whatever retrieval returned, so a handful of verbose
postings could push a request past the context window -- a failure that appears
only for the users with the most matches.

**Sanitisation.** Retrieved text is third-party content. It is truncated,
stripped of anything resembling prompt structure, and fenced with markers the
system prompt names explicitly. See `security/sanitization.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from careerlens.domain.models import Citation, RetrievedJob
from careerlens.domain.services import explain_match
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.observability import get_logger
from careerlens.security.sanitization import sanitize_untrusted

log = get_logger(__name__)

#: Characters of a single posting's excerpt kept in the context block. Postings
#: run to several thousand characters; the retrieved chunks are the part that
#: matched, and beyond ~1400 characters the marginal token buys little.
MAX_EXCERPT_CHARS = 1400

_EMPTY_CONTEXT = (
    "No job postings were retrieved for this query. You have no postings to "
    "recommend. Tell the user that nothing in the indexed corpus matched, "
    "suggest concretely how to broaden the search, and set "
    "insufficient_context to true."
)


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """The rendered context block plus what it was built from."""

    text: str
    citations: tuple[Citation, ...]
    match_notes: str
    included_job_ids: frozenset[str]
    dropped_for_budget: int = 0
    char_count: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.included_job_ids


def build_context(
    jobs: Sequence[RetrievedJob],
    *,
    profile: ResumeProfile | None = None,
    char_budget: int = 9_000,
    sanitize: bool = True,
) -> BuiltContext:
    """Render retrieved postings into a prompt-ready, citable block."""
    if not jobs:
        return BuiltContext(
            text=_EMPTY_CONTEXT,
            citations=(),
            match_notes="No postings retrieved, so no match analysis was computed.",
            included_job_ids=frozenset(),
        )

    blocks: list[str] = []
    citations: list[Citation] = []
    notes: list[str] = []
    included: set[str] = set()
    used = 0
    dropped = 0

    for job in jobs:
        block = _render_job(job, sanitize=sanitize)
        if used + len(block) > char_budget and blocks:
            # Rank order means what we drop is what mattered least.
            dropped += 1
            continue
        blocks.append(block)
        used += len(block)
        included.add(job.job_id)
        citations.append(Citation.from_job(job))
        notes.append(_match_note(job, profile))

    if dropped:
        log.info(
            "context.truncated",
            included=len(blocks),
            dropped=dropped,
            char_budget=char_budget,
        )

    return BuiltContext(
        text="\n\n".join(blocks),
        citations=tuple(citations),
        match_notes="\n".join(notes) if notes else "No match analysis available.",
        included_job_ids=frozenset(included),
        dropped_for_budget=dropped,
        char_count=used,
    )


def _render_job(job: RetrievedJob, *, sanitize: bool) -> str:
    """One posting, in the fixed format the answer prompt refers to."""
    posting = job.posting
    excerpt = job.excerpt[:MAX_EXCERPT_CHARS]
    if sanitize:
        excerpt = sanitize_untrusted(excerpt)

    lines = [
        f"[{job.rank}] job_id: {job.job_id}",
        f"title: {posting.title}",
        f"company: {posting.company}",
    ]
    if posting.location:
        lines.append(f"location: {posting.location}")
    if posting.seniority.value != "unknown":
        lines.append(f"seniority: {posting.seniority}")
    if posting.employment_type.value != "unknown":
        lines.append(f"employment_type: {posting.employment_type}")
    if posting.work_mode.value != "unknown":
        lines.append(f"work_mode: {posting.work_mode}")
    if posting.url:
        lines.append(f"apply_url: {posting.url}")
    lines.append(f"excerpt: {excerpt}")
    return "\n".join(lines)


def _match_note(job: RetrievedJob, profile: ResumeProfile | None) -> str:
    """Deterministic match analysis handed to the generator as ground truth.

    Computing skill overlap in code and passing the result in means the model is
    reasoning *about* a verified fact rather than estimating one. It stops the
    common failure where a model asserts a candidate "brings strong Kubernetes
    experience" because the posting asked for it.
    """
    if profile is None or not profile.skills:
        return f"{job.job_id}: no candidate profile available for match analysis."

    explanation = explain_match(
        job.posting,
        candidate_skills=profile.skills,
        candidate_seniority=profile.seniority,
        preferred_locations=profile.preferred_locations,
        matched_text=job.excerpt,
    )
    return f"{job.job_id}: {explanation.summary()}"


def render_conversation(
    turns: Sequence[tuple[str, str]], *, max_chars: int = 2_000
) -> str:
    """Render recent turns for a prompt, newest-biased and bounded.

    Walks backwards so that when the budget binds it is the oldest turns that
    are lost, then restores chronological order. Dumping an entire conversation
    into every request is how token cost grows without bound over a session.
    """
    if not turns:
        return "(no previous messages)"

    kept: list[str] = []
    used = 0
    for user_text, assistant_text in reversed(turns):
        block = f"User: {user_text}\nAssistant: {assistant_text}"
        if used + len(block) > max_chars and kept:
            break
        kept.append(block)
        used += len(block)

    return "\n\n".join(reversed(kept))
