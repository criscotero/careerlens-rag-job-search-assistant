"""Deterministic domain rules.

These are the decisions taken away from the LLM, so they carry the burden of
being exactly right. Every case here was chosen because getting it wrong
produces a plausible-looking but incorrect match explanation shown to someone
making a career decision.
"""

from __future__ import annotations

import pytest

from careerlens.domain.models import EmploymentType, JobPosting, Seniority, WorkMode
from careerlens.domain.services import (
    canonical_skill,
    describe_seniority_fit,
    explain_match,
    infer_work_mode,
    location_matches,
    normalise_employment_type,
    normalise_seniority,
    seniority_gap,
    skill_overlap,
)

pytestmark = pytest.mark.unit


class TestSeniorityNormalisation:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Mid-Senior level", Seniority.SENIOR),
            ("Entry level", Seniority.ENTRY),
            ("Associate", Seniority.ASSOCIATE),
            ("Director", Seniority.DIRECTOR),
            ("Executive", Seniority.EXECUTIVE),
            ("Internship", Seniority.INTERNSHIP),
            ("Not Applicable", Seniority.UNKNOWN),
            ("", Seniority.UNKNOWN),
            (None, Seniority.UNKNOWN),
        ],
    )
    def test_corpus_labels(self, raw: object, expected: Seniority) -> None:
        """Every literal value the corpus's Seniority column contains."""
        assert normalise_seniority(raw) is expected

    def test_mid_senior_is_not_mid(self) -> None:
        """ "Mid-Senior level" is the corpus's most common value.

        Matching it as MID rather than SENIOR would mislabel roughly a third of
        the index.
        """
        assert normalise_seniority("Mid-Senior level") is Seniority.SENIOR
        assert normalise_seniority("Mid-level") is Seniority.MID

    def test_executive_word_is_recognised(self) -> None:
        """Regression: the bare word was not matched, so every executive
        posting normalised to UNKNOWN and became unfilterable."""
        assert normalise_seniority("Executive") is Seniority.EXECUTIVE

    def test_title_fallback_when_label_is_absent(self) -> None:
        assert (
            normalise_seniority(None, title="Senior Software Engineer")
            is Seniority.SENIOR
        )
        assert (
            normalise_seniority("Not Applicable", title="Junior Developer")
            is Seniority.ENTRY
        )

    def test_explicit_label_beats_title(self) -> None:
        """The corpus contains a "Lead ... Engineer" labelled "Internship".

        That is an upstream data error, and the explicit label still wins:
        overriding labels with titles would corrupt the many cases where the
        title is the weaker signal.
        """
        assert (
            normalise_seniority("Internship", title="Lead Data Science Engineer")
            is Seniority.INTERNSHIP
        )

    def test_nan_from_pandas(self) -> None:
        assert normalise_seniority(float("nan")) is Seniority.UNKNOWN


class TestEmploymentAndWorkMode:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Full-time", EmploymentType.FULL_TIME),
            ("Part-time", EmploymentType.PART_TIME),
            ("Contract", EmploymentType.CONTRACT),
            ("Internship", EmploymentType.INTERNSHIP),
            ("Other", EmploymentType.OTHER),
            (None, EmploymentType.UNKNOWN),
        ],
    )
    def test_employment(self, raw: object, expected: EmploymentType) -> None:
        assert normalise_employment_type(raw) is expected

    def test_remote_from_location(self) -> None:
        assert infer_work_mode("Remote, United States") is WorkMode.REMOTE

    def test_hybrid_beats_remote(self) -> None:
        """ "Hybrid remote" is hybrid, and the order of checks must reflect it."""
        assert infer_work_mode("Hybrid remote - Seattle") is WorkMode.HYBRID

    def test_only_the_opening_of_the_description_is_scanned(self) -> None:
        """Scanning the whole body matches boilerplate.

        "Remote work may be discussed at offer stage" buried in paragraph nine
        does not make a posting remote.
        """
        body = "Onsite role in Austin. " + "filler " * 400 + " remote possible"
        assert infer_work_mode("Austin, TX", body) is not WorkMode.REMOTE


class TestSkillOverlap:
    def test_substring_matches_are_rejected(self) -> None:
        """Whole-token matching.

        Substring matching counts "r" as present in "architecture" and "go" in
        "algorithm", which on its own makes coverage scores meaningless.
        """
        matched, missing, _ = skill_overlap(["r", "go"], "architecture and algorithms")
        assert matched == ()
        assert set(missing) == {"r", "go"}

    def test_punctuation_bearing_skills_survive(self) -> None:
        matched, _, _ = skill_overlap(
            ["c++", "c#"], "Experience with C++ and C# required"
        )
        assert set(matched) == {"c++", "c#"}

    def test_aliases_resolve(self) -> None:
        matched, _, _ = skill_overlap(["k8s"], "We run Kubernetes in production")
        assert matched == ("k8s",)

    def test_surface_form_also_matches(self) -> None:
        """ "k8s" must match a posting that spells it "k8s"."""
        matched, _, _ = skill_overlap(["k8s"], "Our k8s clusters are large")
        assert matched == ("k8s",)

    def test_coverage_arithmetic(self) -> None:
        matched, missing, coverage = skill_overlap(
            ["python", "rust", "sql", "haskell"], "We use Python and SQL daily"
        )
        assert set(matched) == {"python", "sql"}
        assert set(missing) == {"rust", "haskell"}
        assert coverage == 0.5

    def test_duplicates_counted_once(self) -> None:
        _, _, coverage = skill_overlap(["Python", "python", "PYTHON"], "python role")
        assert coverage == 1.0

    def test_empty_skills_is_zero_not_one(self) -> None:
        assert skill_overlap([], "anything")[2] == 0.0

    @pytest.mark.parametrize("skill", ["", "   ", "!!!"])
    def test_degenerate_skills_ignored(self, skill: str) -> None:
        assert skill_overlap([skill], "text")[2] == 0.0

    def test_canonical_skill_folding(self) -> None:
        assert canonical_skill("PostgreSQL  ") == "postgresql"
        assert canonical_skill("Postgres") == "postgresql"
        assert canonical_skill("C#") == "csharp"


class TestSeniorityFit:
    def test_gap_is_signed(self) -> None:
        assert seniority_gap(Seniority.MID, Seniority.SENIOR) == 1
        assert seniority_gap(Seniority.SENIOR, Seniority.MID) == -1
        assert seniority_gap(Seniority.SENIOR, Seniority.SENIOR) == 0

    def test_unknown_sorts_as_mid(self) -> None:
        """UNKNOWN must not be treated as the bottom of the ladder.

        A fifth of the corpus has no usable seniority label; ranking those as
        internships would penalise them systematically.
        """
        assert Seniority.UNKNOWN.rank == Seniority.MID.rank

    @pytest.mark.parametrize(
        ("delta", "fragment"),
        [
            (-3, "below"),
            (-1, "slightly junior"),
            (0, "matches"),
            (1, "small step"),
            (3, "significant"),
        ],
    )
    def test_fit_labels(self, delta: int, fragment: str) -> None:
        assert fragment in describe_seniority_fit(delta)


class TestLocationAndExplanation:
    @pytest.fixture
    def posting(self) -> JobPosting:
        return JobPosting(
            job_id="job-1",
            title="Senior Platform Engineer",
            company="Acme",
            location="Berlin, Germany",
            description="Kubernetes and Terraform at scale. Go and Python.",
            seniority=Seniority.SENIOR,
        )

    def test_no_preference_is_none_not_false(self, posting: JobPosting) -> None:
        """None distinguishes "not asked" from "asked and not met"."""
        assert location_matches([], posting) is None

    def test_preference_met(self, posting: JobPosting) -> None:
        assert location_matches(["Berlin"], posting) is True

    def test_preference_not_met(self, posting: JobPosting) -> None:
        assert location_matches(["Tokyo"], posting) is False

    def test_remote_satisfies_any_preference(self) -> None:
        remote = JobPosting(
            job_id="job-2",
            title="Engineer",
            company="Acme",
            location="Remote",
            work_mode=WorkMode.REMOTE,
        )
        assert location_matches(["Tokyo"], remote, open_to_remote=True) is True

    def test_explanation_is_computed_not_guessed(self, posting: JobPosting) -> None:
        explanation = explain_match(
            posting,
            candidate_skills=["kubernetes", "terraform", "rust"],
            candidate_seniority=Seniority.MID,
            preferred_locations=["Berlin"],
        )
        assert set(explanation.matched_skills) == {"kubernetes", "terraform"}
        assert explanation.missing_skills == ("rust",)
        assert explanation.skill_coverage == pytest.approx(2 / 3)
        assert explanation.seniority_delta == 1
        assert explanation.location_match is True
        assert "kubernetes" in explanation.summary()

    def test_explanation_scores_against_shown_text(self, posting: JobPosting) -> None:
        """When only an excerpt was shown, score against the excerpt.

        Otherwise the explanation cites evidence the user never saw.
        """
        explanation = explain_match(
            posting, candidate_skills=["kubernetes"], matched_text="Nothing relevant."
        )
        assert explanation.matched_skills == ()
