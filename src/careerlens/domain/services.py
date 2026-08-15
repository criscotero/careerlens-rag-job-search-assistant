"""Deterministic domain rules.

These are the decisions the LLM is *not* asked to make. Normalising "Mid-Senior
level" to a seniority rank, deciding whether a candidate's skills cover a
posting's requirements, and measuring the seniority gap are all rule-shaped
problems with exact answers. Asking a model to do them would make the output
non-reproducible, unverifiable, and needlessly expensive.

The LLM's job is the part that genuinely needs language understanding:
extracting a skill list from prose, and writing the final explanation. The
scoring in between is here, in code, covered by unit tests.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

from careerlens.domain.models import (
    EmploymentType,
    JobPosting,
    MatchExplanation,
    Seniority,
    WorkMode,
)

# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
_SENIORITY_PATTERNS: tuple[tuple[re.Pattern[str], Seniority], ...] = (
    (re.compile(r"\bintern(ship)?\b|\btrainee\b"), Seniority.INTERNSHIP),
    (
        re.compile(r"\bentry[\s-]?level\b|\bgraduate\b|\bjunior\b|\bjr\.?\b"),
        Seniority.ENTRY,
    ),
    (re.compile(r"\bassociate\b"), Seniority.ASSOCIATE),
    # "Executive" is a literal value in the corpus's Seniority level column, so
    # the bare word must match -- without it, every executive posting normalised
    # to UNKNOWN and became unfilterable.
    (
        re.compile(
            r"\bexecutive\b|\bc[-\s]?level\b|\bchief\b|\bcto\b|\bceo\b|\bcfo\b"
            r"|\bvp\b|\bvice president\b"
        ),
        Seniority.EXECUTIVE,
    ),
    (re.compile(r"\bdirector\b|\bhead of\b"), Seniority.DIRECTOR),
    (re.compile(r"\bprincipal\b|\bstaff\b|\blead\b|\bmanager\b"), Seniority.LEAD),
    # "Mid-Senior level" is the most common value in the corpus and must be
    # matched before the bare \bsenior\b rule below.
    (re.compile(r"\bmid[\s-]?senior\b"), Seniority.SENIOR),
    (re.compile(r"\bsenior\b|\bsr\.?\b"), Seniority.SENIOR),
    (re.compile(r"\bmid[\s-]?level\b|\bintermediate\b"), Seniority.MID),
)

_EMPLOYMENT_PATTERNS: tuple[tuple[re.Pattern[str], EmploymentType], ...] = (
    (re.compile(r"\bfull[\s-]?time\b"), EmploymentType.FULL_TIME),
    (re.compile(r"\bpart[\s-]?time\b"), EmploymentType.PART_TIME),
    (re.compile(r"\bcontract(or)?\b|\bfreelance\b|\bb2b\b"), EmploymentType.CONTRACT),
    (re.compile(r"\btemporary\b|\btemp\b|\bseasonal\b"), EmploymentType.TEMPORARY),
    (re.compile(r"\bintern(ship)?\b"), EmploymentType.INTERNSHIP),
    (re.compile(r"\bvolunteer\b"), EmploymentType.VOLUNTEER),
    (re.compile(r"\bother\b"), EmploymentType.OTHER),
)

_REMOTE_RE = re.compile(r"\bremote\b|\bwork from home\b|\bwfh\b|\bdistributed\b")
_HYBRID_RE = re.compile(r"\bhybrid\b|\bflexible location\b")
_ONSITE_RE = re.compile(r"\bon[\s-]?site\b|\bin[\s-]?office\b|\bin[\s-]?person\b")


def _normalise_text(value: object) -> str:
    """Lowercase, strip accents, collapse whitespace.

    Accepts any object rather than just `str | None` because these functions are
    fed straight from pandas, where a missing cell is a float NaN, not None.
    Coercing here keeps every caller from having to remember that.
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
        if value.lower() in {"nan", "none", "nat"}:
            return ""
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFKD", value)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def normalise_seniority(raw: object, *, title: object = None) -> Seniority:
    """Map a free-text seniority label onto the ladder.

    `title` is a fallback, used only when the explicit label is absent or
    unusable. In this corpus 28% of postings carry "Not Applicable" or nothing
    at all, and leaving those UNKNOWN made more than a quarter of the index
    invisible to any seniority filter.

    Precedence matters: an explicit label always wins, even when it looks wrong.
    The corpus contains a posting titled "Lead Data Science Engineer" labelled
    "Internship" -- a genuine upstream data error. Overriding the label with the
    title would fix that one case and silently corrupt the many where the title
    is the less reliable signal ("Data Scientist II" tells you nothing).
    """
    text = _normalise_text(raw)
    if text and text not in {"not applicable", "n a", "na"}:
        for pattern, level in _SENIORITY_PATTERNS:
            if pattern.search(text):
                return level

    title_text = _normalise_text(title)
    if title_text:
        for pattern, level in _SENIORITY_PATTERNS:
            if pattern.search(title_text):
                return level
    return Seniority.UNKNOWN


def normalise_employment_type(raw: object) -> EmploymentType:
    text = _normalise_text(raw)
    if not text:
        return EmploymentType.UNKNOWN
    for pattern, kind in _EMPLOYMENT_PATTERNS:
        if pattern.search(text):
            return kind
    return EmploymentType.UNKNOWN


def infer_work_mode(location: object, description: object = None) -> WorkMode:
    """Infer remote/hybrid/onsite.

    The corpus has no work-mode column, so this reads the location field first
    (where "Remote" is usually explicit) and falls back to the opening of the
    description. Only the opening: scanning a whole posting for "remote" matches
    boilerplate like "remote possibility discussed at offer stage".
    """
    location_text = _normalise_text(location)
    if _HYBRID_RE.search(location_text):
        return WorkMode.HYBRID
    if _REMOTE_RE.search(location_text):
        return WorkMode.REMOTE

    head = _normalise_text(description)[:600]
    if _HYBRID_RE.search(head):
        return WorkMode.HYBRID
    if _REMOTE_RE.search(head):
        return WorkMode.REMOTE
    if _ONSITE_RE.search(head):
        return WorkMode.ONSITE
    return WorkMode.UNKNOWN


# --------------------------------------------------------------------------- #
# Skill comparison
# --------------------------------------------------------------------------- #
#: Skills whose surface forms differ enough that exact matching misses them.
#: Deliberately small and hand-checked: a large synonym table would need its own
#: evaluation, and a wrong alias silently inflates every match score.
_SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "postgres": "postgresql",
    "psql": "postgresql",
    "k8s": "kubernetes",
    "gcp": "google cloud",
    "aws": "amazon web services",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "ci/cd": "cicd",
    "ci cd": "cicd",
    "node": "nodejs",
    "node.js": "nodejs",
    "react.js": "react",
    "reactjs": "react",
    "vue.js": "vue",
    "golang": "go",
    "c sharp": "csharp",
    "c#": "csharp",
    "rest api": "rest",
    "restful": "rest",
}


def canonical_skill(skill: str) -> str:
    """Fold a skill to a comparable form."""
    text = _normalise_text(skill)
    # Keep '#' and '+' so c# and c++ survive; drop other punctuation.
    text = re.sub(r"[^\w\s#+./-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return _SKILL_ALIASES.get(text, text)


def _skill_present(skill: str, haystack: str) -> bool:
    """Whole-token containment check.

    Substring matching would count "r" as present in "architecture" and "go" in
    "algorithm", which was enough on its own to make naive coverage scores
    meaningless.
    """
    if not skill:
        return False
    pattern = re.compile(rf"(?<![\w#+]){re.escape(skill)}(?![\w#+])")
    return bool(pattern.search(haystack))


def skill_overlap(
    candidate_skills: Iterable[str],
    posting_text: str,
) -> tuple[tuple[str, ...], tuple[str, ...], float]:
    """Split the candidate's skills into those the posting mentions and not.

    Returns ``(matched, missing, coverage)`` where coverage is
    ``len(matched) / len(skills)``.

    This measures *candidate coverage of the posting's language*, not the
    reverse; we do not have a reliable requirement list per posting, and
    inventing one with an LLM would put an unverifiable number in front of a
    user making career decisions.
    """
    haystack = _normalise_text(posting_text)
    matched: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()

    for raw in candidate_skills:
        canonical = canonical_skill(raw)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        # Try the canonical form and the original surface form: the corpus may
        # spell it either way ("k8s" vs "kubernetes").
        surface = _normalise_text(raw)
        found = _skill_present(canonical, haystack) or (
            surface != canonical and _skill_present(surface, haystack)
        )
        (matched if found else missing).append(raw.strip())

    total = len(matched) + len(missing)
    coverage = len(matched) / total if total else 0.0
    return tuple(matched), tuple(missing), coverage


def seniority_gap(candidate: Seniority, posting: Seniority) -> int:
    """Signed distance on the ladder: positive when the posting is more senior."""
    return posting.rank - candidate.rank


def describe_seniority_fit(delta: int) -> str:
    """Turn the gap into a label the UI and prompt can use verbatim."""
    if delta <= -2:
        return "below your level"
    if delta == -1:
        return "slightly junior"
    if delta == 0:
        return "matches your level"
    if delta == 1:
        return "a small step up"
    return "a significant step up"


def location_matches(
    preferred: Sequence[str],
    posting: JobPosting,
    *,
    open_to_remote: bool = True,
) -> bool | None:
    """Whether a posting satisfies the candidate's location preferences.

    Returns None when there is nothing to compare, so callers can distinguish
    "no preference expressed" from "preference not met".
    """
    if not preferred:
        return None
    if open_to_remote and posting.work_mode is WorkMode.REMOTE:
        return True
    haystack = _normalise_text(posting.location)
    if not haystack:
        return None
    return any(_normalise_text(place) in haystack for place in preferred if place)


def explain_match(
    posting: JobPosting,
    *,
    candidate_skills: Sequence[str],
    candidate_seniority: Seniority = Seniority.UNKNOWN,
    preferred_locations: Sequence[str] = (),
    open_to_remote: bool = True,
    matched_text: str | None = None,
) -> MatchExplanation:
    """Compute, in code, why this posting was surfaced.

    `matched_text` lets the caller score against the retrieved excerpt rather
    than the full description when only the excerpt was actually shown to the
    user -- keeping the explanation consistent with the evidence.
    """
    text = matched_text if matched_text is not None else posting.description
    haystack = f"{posting.title}\n{text}"
    matched, missing, coverage = skill_overlap(candidate_skills, haystack)
    delta = seniority_gap(candidate_seniority, posting.seniority)

    return MatchExplanation(
        matched_skills=matched,
        missing_skills=missing,
        skill_coverage=coverage,
        seniority_delta=delta,
        seniority_fit=describe_seniority_fit(delta),
        location_match=location_matches(
            preferred_locations, posting, open_to_remote=open_to_remote
        ),
    )
