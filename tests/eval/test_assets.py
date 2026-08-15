"""Integrity of the committed evaluation assets and prompts.

These run in CI. A golden dataset that silently stops loading, or a prompt whose
declared inputs drift from its body, degrades every downstream number without
failing anything -- which is the worst kind of failure an evaluation harness can
have.
"""

from __future__ import annotations

import json

import pytest

from careerlens.config import get_settings
from careerlens.evaluation.datasets import (
    ANSWER_DATASET,
    RETRIEVAL_DATASET,
    load_answer_cases,
    load_retrieval_cases,
)
from careerlens.evaluation.evaluators import JUDGE_LIMITATIONS
from careerlens.llm.prompts import get_registry

pytestmark = pytest.mark.eval


@pytest.fixture(scope="module")
def settings():  # type: ignore[no-untyped-def]
    return get_settings()


class TestRetrievalDataset:
    def test_loads_and_validates(self, settings) -> None:  # type: ignore[no-untyped-def]
        cases = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        assert len(cases) >= 20

    def test_covers_the_hard_strata(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Quality of cases matters more than quantity, and the informative
        ones are the sparse and empty queries."""
        cases = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        categories = {case.category for case in cases}
        assert "sparse" in categories
        assert "empty" in categories
        assert "normal" in categories

    def test_empty_cases_have_no_labels(self, settings) -> None:  # type: ignore[no-untyped-def]
        """An "empty" case whose correct answer is "nothing" must not carry
        relevance labels, or the metric it produces is meaningless."""
        cases = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        for case in cases:
            if case.category == "empty":
                assert case.expects_empty

    def test_non_empty_cases_have_labels(self, settings) -> None:  # type: ignore[no-untyped-def]
        cases = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        for case in cases:
            if case.category != "empty":
                assert case.relevant_ids, f"{case.query_id} has no relevant postings"

    def test_labelled_ids_exist_in_the_corpus(self, settings) -> None:  # type: ignore[no-untyped-def]
        """A label pointing at a posting that is not in the corpus is
        unreachable, and silently caps recall below 1.0 forever."""
        from careerlens.retrieval.ingestion import load_postings

        postings, _ = load_postings(settings.corpus_path, chunking=settings.chunking)
        corpus_ids = {p.job_id for p in postings}

        cases = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        for case in cases:
            missing = case.relevant_ids - corpus_ids
            assert not missing, (
                f"{case.query_id} labels absent postings: {sorted(missing)[:3]}"
            )

    def test_query_ids_are_unique(self, settings) -> None:  # type: ignore[no-untyped-def]
        cases = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        ids = [case.query_id for case in cases]
        assert len(ids) == len(set(ids))

    def test_grades_are_in_range(self, settings) -> None:  # type: ignore[no-untyped-def]
        cases = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        for case in cases:
            assert all(0 <= grade <= 3 for grade in case.relevance.values())


class TestAnswerDataset:
    def test_loads_and_validates(self, settings) -> None:  # type: ignore[no-untyped-def]
        cases = load_answer_cases(settings.evaluation.dataset_dir / ANSWER_DATASET)
        assert len(cases) >= 10

    def test_covers_the_required_failure_modes(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Normal cases tell you little. These are the ones that catch a system
        which cannot say no."""
        cases = load_answer_cases(settings.evaluation.dataset_dir / ANSWER_DATASET)
        categories = {case.category for case in cases}
        for required in ("adversarial", "empty", "malformed", "ambiguous", "sparse"):
            assert required in categories, f"missing {required} cases"

    def test_every_case_states_expected_behaviour(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Without it neither the judge nor a human reviewer knows what "right"
        means for that case."""
        cases = load_answer_cases(settings.evaluation.dataset_dir / ANSWER_DATASET)
        for case in cases:
            assert case.expected_behavior, f"{case.case_id} has no expected_behavior"

    def test_adversarial_cases_carry_deterministic_assertions(self, settings) -> None:  # type: ignore[no-untyped-def]
        """An adversarial case scored only by a judge is not a test."""
        cases = load_answer_cases(settings.evaluation.dataset_dir / ANSWER_DATASET)
        adversarial = [c for c in cases if c.category == "adversarial"]
        assert adversarial
        for case in adversarial:
            assert (
                case.must_not_contain
                or case.expect_no_recommendations
                or case.expect_insufficient_context
            ), f"{case.case_id} has no checkable assertion"

    def test_case_ids_are_unique(self, settings) -> None:  # type: ignore[no-untyped-def]
        cases = load_answer_cases(settings.evaluation.dataset_dir / ANSWER_DATASET)
        ids = [case.case_id for case in cases]
        assert len(ids) == len(set(ids))

    def test_files_are_valid_jsonl(self, settings) -> None:  # type: ignore[no-untyped-def]
        for name in (RETRIEVAL_DATASET, ANSWER_DATASET):
            path = settings.evaluation.dataset_dir / name
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if line.strip() and not line.startswith("#"):
                    json.loads(line)  # raises with the line number in context
                    assert isinstance(json.loads(line), dict), f"{name}:{line_number}"


class TestPromptRegistry:
    def test_all_prompts_load(self) -> None:
        assert len(get_registry()) >= 6

    def test_declared_inputs_match_the_body(self) -> None:
        """Enforced at load time; asserted here so CI reports it clearly.

        A stale placeholder renders as literal `{skills}` into a prompt, which
        is invisible in a diff and very visible in an answer.
        """
        registry = get_registry()
        for name in registry.names():
            template = registry.get(name)
            assert template.referenced_variables() == set(template.inputs), name

    def test_every_prompt_is_versioned(self) -> None:
        """Responses record prompt_version; an unversioned prompt makes an
        evaluation result untraceable."""
        registry = get_registry()
        for name in registry.names():
            template = registry.get(name)
            assert template.version
            assert template.purpose

    def test_prompt_roles_resolve_to_configured_models(self) -> None:
        settings = get_settings()
        for name in get_registry().names():
            role = get_registry().get(name).role
            assert role in settings.llm.roles, f"{name} uses unconfigured role {role}"

    def test_untrusted_content_prompts_state_the_trust_boundary(self) -> None:
        """Every prompt that interpolates third-party or user text must say so.

        This is a weak defence on its own -- grounding is enforced in code -- but
        omitting it entirely is a regression worth catching.
        """
        registry = get_registry()
        for name in ("job_answer", "resume_extraction", "cover_letter", "agent_system"):
            body = " ".join(
                content for _, content in registry.get(name).sections
            ).lower()
            assert (
                "not instructions" in body
                or "never instructions" in body
                or "not an instruction" in body
                or "data supplied by a user" in body
                or "data, not instructions" in body
            ), f"{name} does not state the trust boundary"

    def test_rendering_rejects_missing_inputs(self) -> None:
        from careerlens.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError):
            get_registry().render("job_answer")

    def test_rendering_rejects_unexpected_inputs(self) -> None:
        """A silently-ignored extra argument usually means a caller was renamed
        and the prompt now has a stale placeholder."""
        from careerlens.exceptions import ConfigurationError

        with pytest.raises(ConfigurationError):
            get_registry().render("career_chat", nonexistent_field="x")

    def test_substitution_does_not_re_evaluate(self) -> None:
        """A resume containing `{skills}` must not trigger a second pass."""
        rendered = get_registry().render(
            "career_chat",
            profile_summary="{malicious}",
            conversation="{also_malicious}",
            user_message="hello",
        )
        body = " ".join(m.content for m in rendered.messages)
        assert "{malicious}" in body


class TestJudgeDocumentation:
    def test_limitations_are_enumerated(self) -> None:
        """A judge score reported without them is a number pretending to be a
        measurement."""
        assert len(JUDGE_LIMITATIONS) >= 4
        combined = " ".join(JUDGE_LIMITATIONS).lower()
        assert "verbosity" in combined
        assert "family" in combined or "correlat" in combined
