"""Output policies: the deterministic checks a model answer must pass.

This is where the system stops trusting the model. Everything upstream --
prompts, schemas, sanitisation -- makes good behaviour likely. These checks make
bad behaviour *detectable*, which is a different and stronger property.

Two policies:

**Citation grounding.** Every `job_id` an answer cites must be in the set that
was retrieved for that request. This turns the hardest question in RAG ("did it
hallucinate?") into set membership, for the class of hallucination that matters
most here: recommending a job that does not exist. It cannot catch a fabricated
*detail* about a real posting -- nothing deterministic can -- but it makes the
severe failure impossible to serve.

**Claim support.** A cover letter's enumerated claims are checked against the
candidate's own profile. A letter asserting experience the candidate never
listed goes to an employer under their name; that is the highest-harm output
this system produces, and it is worth a check that can produce false positives.

Both return a verdict rather than raising, so the caller decides between
blocking, degrading, and annotating -- a decision that depends on the endpoint,
not on the policy.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from careerlens.domain.services import canonical_skill
from careerlens.llm.schemas.answer import GroundedAnswer
from careerlens.llm.schemas.letter import CoverLetterDraft
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.observability import get_logger
from careerlens.observability.metrics import grounding_checks, policy_blocks

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PolicyVerdict:
    """The outcome of a policy check."""

    allowed: bool
    policy: str
    violations: tuple[str, ...] = ()
    #: Detail for logs and API diagnostics; never shown verbatim to end users.
    details: dict[str, object] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        if self.allowed:
            return f"{self.policy}: passed"
        return f"{self.policy}: {len(self.violations)} violation(s)"


def check_citation_grounding(
    answer: GroundedAnswer,
    *,
    retrieved_job_ids: Collection[str],
) -> PolicyVerdict:
    """Verify every cited job_id was actually retrieved."""
    retrieved = set(retrieved_job_ids)
    cited = answer.cited_job_ids
    ungrounded = sorted(cited - retrieved)

    if ungrounded:
        grounding_checks.labels("ungrounded").inc()
        policy_blocks.labels("citation_grounding").inc()
        log.warning(
            "policy.ungrounded_citations",
            ungrounded_ids=ungrounded[:5],
            cited_count=len(cited),
            retrieved_count=len(retrieved),
        )
        return PolicyVerdict(
            allowed=False,
            policy="citation_grounding",
            violations=tuple(
                f"cited job_id not in retrieved set: {jid}" for jid in ungrounded
            ),
            details={"ungrounded_ids": ungrounded, "retrieved_count": len(retrieved)},
        )

    # An answer that recommends nothing and says so is correct behaviour, not a
    # failure -- it is exactly what we ask for when retrieval finds no match.
    grounding_checks.labels("grounded").inc()
    return PolicyVerdict(allowed=True, policy="citation_grounding")


def enforce_grounding(
    answer: GroundedAnswer,
    *,
    retrieved_job_ids: Collection[str],
    strict: bool = True,
) -> tuple[GroundedAnswer, PolicyVerdict]:
    """Apply the grounding policy, returning a safe answer.

    In strict mode an ungrounded answer is replaced entirely rather than having
    the bad citations stripped. Stripping would leave prose that still discusses
    a job the user cannot see -- a more confusing failure than an honest one.
    """
    verdict = check_citation_grounding(answer, retrieved_job_ids=retrieved_job_ids)
    if verdict.allowed or not strict:
        if not verdict.allowed:
            # Non-strict: keep only the citations that check out.
            grounded = [
                rec
                for rec in answer.recommendations
                if rec.job_id in set(retrieved_job_ids)
            ]
            return answer.model_copy(update={"recommendations": grounded}), verdict
        return answer, verdict

    return (
        GroundedAnswer(
            answer=(
                "I could not produce a reliable answer for this request: the "
                "draft referenced job postings that were not in the search "
                "results, so it has been withheld. Please rephrase your search "
                "and try again."
            ),
            recommendations=[],
            insufficient_context=True,
        ),
        verdict,
    )


def check_claim_support(
    letter: CoverLetterDraft,
    *,
    profile: ResumeProfile,
    min_supported_ratio: float = 0.6,
) -> PolicyVerdict:
    """Check a letter's claims against the candidate's own profile.

    Matching is token-overlap against the profile's skills, titles and domains,
    which is intentionally lenient: "built data pipelines in Python" should match
    a profile listing `python`, and demanding exact phrases would flag every
    well-written sentence.

    The consequence of that leniency is that this catches *wholesale*
    fabrication -- a claim sharing no vocabulary with the profile -- rather than
    subtle exaggeration. The ratio threshold reflects that: a letter where most
    claims are unsupported is a fabrication; one or two loose paraphrases are
    not, and blocking those would make the feature unusable.
    """
    if not letter.claims_made:
        # No enumerated claims means nothing to verify, which is itself a
        # violation of the prompt's contract -- the letter still makes claims,
        # it just did not declare them.
        return PolicyVerdict(
            allowed=False,
            policy="claim_support",
            violations=("letter declared no claims to verify",),
        )

    vocabulary = _profile_vocabulary(profile)
    unsupported: list[str] = []

    for claim in letter.claims_made:
        if not _claim_supported(claim, vocabulary):
            unsupported.append(claim)

    supported_ratio = 1.0 - len(unsupported) / len(letter.claims_made)
    allowed = supported_ratio >= min_supported_ratio

    if not allowed:
        policy_blocks.labels("claim_support").inc()
        log.warning(
            "policy.unsupported_claims",
            unsupported_count=len(unsupported),
            total_claims=len(letter.claims_made),
            supported_ratio=round(supported_ratio, 3),
        )

    return PolicyVerdict(
        allowed=allowed,
        policy="claim_support",
        violations=tuple(f"unsupported claim: {c}" for c in unsupported),
        details={
            "supported_ratio": round(supported_ratio, 3),
            "threshold": min_supported_ratio,
        },
    )


def _profile_vocabulary(profile: ResumeProfile) -> set[str]:
    """Every token the candidate's own profile contains."""
    vocabulary: set[str] = set()
    sources: Sequence[Sequence[str]] = (
        profile.skills,
        profile.job_titles,
        profile.domains,
        [profile.headline],
    )
    for group in sources:
        for item in group:
            canonical = canonical_skill(item)
            vocabulary.add(canonical)
            vocabulary.update(token for token in canonical.split() if len(token) > 2)
    return vocabulary


def _claim_supported(claim: str, vocabulary: set[str]) -> bool:
    """Whether a claim shares meaningful vocabulary with the profile."""
    canonical = canonical_skill(claim)
    if canonical in vocabulary:
        return True
    tokens = {token for token in canonical.split() if len(token) > 2}
    if not tokens:
        return False
    return bool(tokens & vocabulary)
