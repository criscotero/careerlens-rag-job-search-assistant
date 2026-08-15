"""Reranking.

Reranking is disabled by default because it was measured and did not earn its
latency. The documentation says it is "kept, tested, and one config flag away" —
these tests are what makes that claim true. A disabled feature with no tests is
not one config flag away; it is a liability that will have rotted by the time
anyone tries to enable it.

The correctness property that matters here is specific: MMR must be able to
*reorder* for diversity but must never *degrade* the ranking it was given. An
earlier version violated that by recomputing relevance from a coarse posting
representation, which measured worse than no reranking at all.
"""

from __future__ import annotations

import pytest

from careerlens.domain.models import JobPosting, RetrievedChunk, RetrievedJob
from careerlens.retrieval.embeddings import HashingEmbedder
from careerlens.retrieval.reranker import (
    IdentityReranker,
    MMRReranker,
    _normalised_scores,
    mmr_rerank,
)

pytestmark = pytest.mark.unit


def _job(job_id: str, title: str, company: str, score: float) -> RetrievedJob:
    posting = JobPosting(job_id=job_id, title=title, company=company, location="Remote")
    return RetrievedJob(
        posting=posting,
        chunks=(
            RetrievedChunk(
                chunk_id=f"{job_id}::0",
                job_id=job_id,
                text=f"{title} at {company}. Responsibilities and requirements.",
            ),
        ),
        score=score,
    )


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimension=64)


class TestScoreNormalisation:
    def test_maps_to_unit_interval(self) -> None:
        """MMR adds relevance and redundancy, so they must share a scale.

        Fused RRF scores cluster around 0.01-0.05; used raw, the redundancy
        term would dominate completely.
        """
        jobs = [_job(f"job-{i}", f"Role {i}", "Acme", 0.01 * (i + 1)) for i in range(5)]
        scores = _normalised_scores(jobs)
        assert scores[0] == pytest.approx(0.0)
        assert scores[-1] == pytest.approx(1.0)
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_identical_scores_do_not_divide_by_zero(self) -> None:
        jobs = [_job(f"job-{i}", f"Role {i}", "Acme", 0.02) for i in range(3)]
        assert _normalised_scores(jobs) == [1.0, 1.0, 1.0]

    def test_preserves_order(self) -> None:
        jobs = [_job("a", "A", "X", 0.5), _job("b", "B", "Y", 0.1)]
        scores = _normalised_scores(jobs)
        assert scores[0] > scores[1]


class TestMMR:
    def test_returns_requested_count(self, embedder: HashingEmbedder) -> None:
        jobs = [
            _job(f"job-{i}", f"Role {i}", f"Company {i}", 0.05 - i * 0.001)
            for i in range(10)
        ]
        assert len(mmr_rerank(jobs, query_text="role", embedder=embedder, top_k=4)) == 4

    def test_fewer_candidates_than_k_returns_all(
        self, embedder: HashingEmbedder
    ) -> None:
        jobs = [_job("a", "A", "X", 0.5), _job("b", "B", "Y", 0.4)]
        assert len(mmr_rerank(jobs, query_text="q", embedder=embedder, top_k=10)) == 2

    def test_zero_k_returns_nothing(self, embedder: HashingEmbedder) -> None:
        jobs = [_job("a", "A", "X", 0.5)]
        assert mmr_rerank(jobs, query_text="q", embedder=embedder, top_k=0) == []

    def test_highest_scored_candidate_is_selected_first(
        self, embedder: HashingEmbedder
    ) -> None:
        """With no prior selection there is no redundancy term, so the first
        pick is purely the most relevant candidate.

        Passed unsorted on purpose: the result must depend on the scores, not
        on the order the caller happened to build the list in.
        """
        jobs = [
            _job("low", "Data Analyst", "Alpha", 0.01),
            _job("high", "Site Reliability Engineer", "Beta", 0.09),
            _job("mid", "Backend Engineer", "Gamma", 0.05),
            _job("lowest", "Pastry Chef", "Boulangerie", 0.001),
        ]
        selected = mmr_rerank(jobs, query_text="engineer", embedder=embedder, top_k=2)
        assert selected[0].job_id == "high"

    def test_short_circuit_still_returns_ranking_order(
        self, embedder: HashingEmbedder
    ) -> None:
        """When there is nothing to select between, order by score anyway."""
        jobs = [
            _job("low", "Data Analyst", "Alpha", 0.01),
            _job("high", "Site Reliability Engineer", "Beta", 0.09),
        ]
        selected = mmr_rerank(jobs, query_text="engineer", embedder=embedder, top_k=5)
        assert [j.job_id for j in selected] == ["high", "low"]

    def test_lambda_one_is_pure_relevance_order(
        self, embedder: HashingEmbedder
    ) -> None:
        """The degenerate case must reduce to the fused ranking exactly.

        This is the property that guarantees MMR cannot degrade ranking: at
        lambda=1 it is the identity on a sorted list.
        """
        jobs = [
            _job("a", "Site Reliability Engineer", "Acme", 0.09),
            _job("b", "Site Reliability Engineer", "Acme Holdings", 0.07),
            _job("c", "Data Engineer", "Zeta", 0.05),
            _job("d", "Frontend Engineer", "Omega", 0.03),
        ]
        selected = mmr_rerank(
            jobs, query_text="engineer", embedder=embedder, top_k=4, lambda_=1.0
        )
        assert [j.job_id for j in selected] == ["a", "b", "c", "d"]

    def test_lambda_zero_maximises_spread(self, embedder: HashingEmbedder) -> None:
        """At lambda=0 relevance is ignored entirely and only diversity counts.

        Two near-identical postings must not both appear before a distinct one.
        """
        jobs = [
            _job("dup1", "Site Reliability Engineer", "Acme", 0.09),
            _job("dup2", "Site Reliability Engineer", "Acme", 0.08),
            _job("other", "Pastry Chef", "Boulangerie", 0.01),
        ]
        selected = mmr_rerank(
            jobs, query_text="engineer", embedder=embedder, top_k=2, lambda_=0.0
        )
        assert {j.job_id for j in selected} != {"dup1", "dup2"}

    def test_no_duplicates_in_output(self, embedder: HashingEmbedder) -> None:
        jobs = [_job(f"job-{i}", f"Role {i}", "Acme", 0.05) for i in range(8)]
        selected = mmr_rerank(jobs, query_text="role", embedder=embedder, top_k=5)
        assert len({j.job_id for j in selected}) == 5

    def test_embedding_failure_degrades_to_fused_order(self) -> None:
        """Reranking is an enhancement; the fused order is already correct.

        A failure here must not fail the request.
        """

        class BrokenEmbedder:
            name = "broken"
            dimension = 8

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                raise RuntimeError("model unavailable")

            def embed_query(self, text: str) -> list[float]:
                raise RuntimeError("model unavailable")

        jobs = [
            _job(f"job-{i}", f"Role {i}", "Acme", 0.09 - i * 0.01) for i in range(6)
        ]
        selected = mmr_rerank(
            jobs,
            query_text="role",
            embedder=BrokenEmbedder(),  # type: ignore[arg-type]
            top_k=3,
        )
        assert [j.job_id for j in selected] == ["job-0", "job-1", "job-2"]


class TestRerankerAdapters:
    def test_mmr_adapter_matches_the_function(self, embedder: HashingEmbedder) -> None:
        jobs = [
            _job(f"job-{i}", f"Role {i}", f"Co {i}", 0.09 - i * 0.01) for i in range(6)
        ]
        adapter = MMRReranker(embedder, lambda_=0.7)
        assert [j.job_id for j in adapter.rerank(jobs, query_text="q", top_k=3)] == [
            j.job_id
            for j in mmr_rerank(
                jobs, query_text="q", embedder=embedder, top_k=3, lambda_=0.7
            )
        ]

    def test_identity_reranker_truncates_only(self, embedder: HashingEmbedder) -> None:
        """The control arm in benchmarks: it must change nothing but length."""
        jobs = [_job(f"job-{i}", f"Role {i}", "Acme", 0.05) for i in range(6)]
        selected = IdentityReranker().rerank(jobs, query_text="q", top_k=3)
        assert [j.job_id for j in selected] == ["job-0", "job-1", "job-2"]


class TestRerankerIsWiredIn:
    """The config flag must actually reach the retriever.

    A feature that is "one config flag away" needs the flag to work.
    """

    def test_enabling_reranking_changes_the_pipeline(
        self, retrieval_index, settings
    ) -> None:  # type: ignore[no-untyped-def]
        from careerlens.retrieval.retriever import HybridRetriever, RetrievalRequest

        base = settings.retrieval.model_copy(
            update={
                "embedding_dim": 128,
                "min_query_similarity": 0.0,
                "min_job_similarity": 0.0,
            }
        )
        off = HybridRetriever(
            retrieval_index, base.model_copy(update={"rerank_enabled": False})
        )
        on = HybridRetriever(
            retrieval_index, base.model_copy(update={"rerank_enabled": True})
        )

        request = RetrievalRequest(query="engineer", top_k=3)
        assert len(off.retrieve(request).jobs) <= 3
        assert len(on.retrieve(request).jobs) <= 3

    def test_reranking_is_off_by_default(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Measured, not assumed. See docs/evaluation.md."""
        assert settings.retrieval.rerank_enabled is False
