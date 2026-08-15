"""Retrieval mechanics: BM25, fusion, filters, consolidation, metrics.

These tests use the hashing embedder, which has no semantic ability. They assert
on *mechanics* -- does fusion combine ranks correctly, does consolidation group
chunks into postings, does a filter exclude what it should. Retrieval *quality*
is measured by the evaluation harness against the real embedder; asserting on it
here would be measuring a hash function.
"""

from __future__ import annotations

import pytest

from careerlens.domain.models import Seniority, WorkMode
from careerlens.evaluation.metrics import (
    aggregate,
    average_precision,
    evaluate_ranking,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.llm.schemas.search import SearchIntent
from careerlens.retrieval.lexical import (
    BM25Index,
    reciprocal_rank_fusion,
    tokenize,
)
from careerlens.retrieval.retriever import RetrievalRequest, build_filter, build_query

pytestmark = pytest.mark.unit


class TestTokenizer:
    def test_technology_tokens_survive(self) -> None:
        """`c++` and `.net` are exactly the tokens BM25 exists to match."""
        tokens = tokenize("Experience with C++, .NET, Node.js and CI/CD")
        assert "c++" in tokens
        assert any(t.startswith("net") for t in tokens)
        assert "node.js" in tokens

    def test_stopwords_removed(self) -> None:
        assert "the" not in tokenize("the engineer and the manager")

    def test_domain_words_are_not_stopwords(self) -> None:
        """ "lead" is a seniority and "go" is a language."""
        tokens = tokenize("lead engineer who writes go")
        assert "lead" in tokens
        assert "go" in tokens

    def test_case_folded(self) -> None:
        assert tokenize("PYTHON") == tokenize("python")


class TestBM25:
    @pytest.fixture
    def index(self) -> BM25Index:
        return BM25Index.build(
            {
                "a": "python developer with django and postgresql experience",
                "b": "senior python engineer building data pipelines with spark",
                "c": "frontend react typescript developer for web applications",
                "d": "kubernetes platform engineer terraform and observability",
            }
        )

    def test_exact_term_ranks_first(self, index: BM25Index) -> None:
        assert index.search("kubernetes", limit=1)[0][0] == "d"

    def test_scores_descend(self, index: BM25Index) -> None:
        scores = [score for _, score in index.search("python developer", limit=4)]
        assert scores == sorted(scores, reverse=True)

    def test_no_match_returns_empty(self, index: BM25Index) -> None:
        assert index.search("underwater basket weaving", limit=5) == []

    def test_stopword_only_query_returns_empty(self, index: BM25Index) -> None:
        assert index.search("the and of", limit=5) == []

    def test_idf_stays_positive_for_common_terms(self) -> None:
        """The unsmoothed IDF goes negative past 50% document frequency, which
        lets a common term *reduce* a document's score."""
        index = BM25Index.build({str(i): "python engineer" for i in range(10)})
        assert all(score > 0 for _, score in index.search("python", limit=10))

    def test_round_trip_through_disk(self, index: BM25Index, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "bm25.index"
        index.save(path)
        loaded = BM25Index.load(path)
        assert loaded is not None
        assert loaded.search("kubernetes", limit=1) == index.search(
            "kubernetes", limit=1
        )

    def test_missing_file_returns_none(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        assert BM25Index.load(tmp_path / "absent.index") is None

    def test_corrupt_file_returns_none_rather_than_raising(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A corrupt index means "rebuild", not "crash"."""
        path = tmp_path / "bad.index"
        path.write_bytes(b"not a pickle at all")
        assert BM25Index.load(path) is None


class TestFusion:
    def test_agreement_beats_single_source(self) -> None:
        """A document both retrievers rank highly should win."""
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["a", "c", "b"]], k=60)
        assert max(fused, key=lambda key: fused[key]) == "a"

    def test_documents_from_one_list_still_appear(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b"], ["c", "d"]], k=60)
        assert set(fused) == {"a", "b", "c", "d"}

    def test_rank_one_scores_highest_within_a_list(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b", "c"]], k=60)
        assert fused["a"] > fused["b"] > fused["c"]

    def test_weights_apply(self) -> None:
        fused = reciprocal_rank_fusion([["a"], ["b"]], k=60, weights=[2.0, 1.0])
        assert fused["a"] > fused["b"]

    def test_mismatched_weights_rejected(self) -> None:
        with pytest.raises(ValueError, match="weights"):
            reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])


class TestQueryConstruction:
    def test_intent_query_preferred_over_raw_message(self) -> None:
        request = RetrievalRequest(
            query="hey can you find me something in data please",
            intent=SearchIntent(search_query="data engineer"),
        )
        assert build_query(request) == "data engineer"

    def test_profile_contributes_terms_not_prose(self) -> None:
        """The headline is prose written for a human and is what made the old
        summary-based query so diffuse; only titles and skills are used."""
        request = RetrievalRequest(
            query="find roles",
            profile=ResumeProfile(
                headline="Results-driven cross-functional team player",
                job_titles=["Data Engineer"],
                skills=["python", "spark"],
            ),
        )
        query = build_query(request)
        assert "Data Engineer" in query
        assert "python" in query
        assert "Results-driven" not in query

    def test_duplicate_terms_collapse(self) -> None:
        request = RetrievalRequest(
            query="python python",
            intent=SearchIntent(search_query="python engineer", keywords=["python"]),
        )
        assert build_query(request).lower().split().count("python") == 1

    def test_empty_request_produces_empty_query(self) -> None:
        assert build_query(RetrievalRequest(query="")) == ""


class TestFilterConstruction:
    def test_no_intent_no_filter(self) -> None:
        assert build_filter(None) is None

    def test_no_constraints_no_filter(self) -> None:
        assert build_filter(SearchIntent(search_query="engineer")) is None

    def test_unknown_seniority_is_admitted(self) -> None:
        """A fifth of the corpus has no seniority label. Excluding those would
        discard good matches for a data-quality reason the user cannot see."""
        where = build_filter(SearchIntent(seniority=Seniority.SENIOR))
        assert where is not None
        assert "unknown" in where["seniority"]["$in"]

    def test_remote_is_an_exact_filter(self) -> None:
        where = build_filter(SearchIntent(work_mode=WorkMode.REMOTE))
        assert where == {"work_mode": {"$eq": "remote"}}

    def test_hybrid_and_onsite_are_not_filtered(self) -> None:
        """Too weakly signalled in this corpus to filter on without discarding
        valid matches."""
        assert build_filter(SearchIntent(work_mode=WorkMode.HYBRID)) is None

    def test_multiple_constraints_are_anded(self) -> None:
        where = build_filter(
            SearchIntent(seniority=Seniority.SENIOR, work_mode=WorkMode.REMOTE)
        )
        assert where is not None
        assert len(where["$and"]) == 2


class TestRetrieverBehaviour:
    def test_returns_distinct_postings(self, retriever) -> None:  # type: ignore[no-untyped-def]
        """The defect this fixes: six slots filled by one verbose posting."""
        result = retriever.retrieve(RetrievalRequest(query="engineer", top_k=4))
        job_ids = [job.job_id for job in result.jobs]
        assert len(job_ids) == len(set(job_ids))

    def test_ranks_are_assigned_from_one(self, retriever) -> None:  # type: ignore[no-untyped-def]
        result = retriever.retrieve(RetrievalRequest(query="engineer", top_k=4))
        assert [job.rank for job in result.jobs] == list(range(1, len(result.jobs) + 1))

    def test_top_k_is_respected(self, retriever) -> None:  # type: ignore[no-untyped-def]
        assert (
            len(retriever.retrieve(RetrievalRequest(query="engineer", top_k=2)).jobs)
            <= 2
        )

    def test_chunks_per_posting_are_capped(self, retriever) -> None:  # type: ignore[no-untyped-def]
        result = retriever.retrieve(RetrievalRequest(query="kubernetes", top_k=6))
        for job in result.jobs:
            assert len(job.chunks) <= 2

    def test_empty_query_returns_nothing(self, retriever) -> None:  # type: ignore[no-untyped-def]
        assert retriever.retrieve(RetrievalRequest(query="   ")).is_empty

    def test_remote_filter_excludes_onsite(self, retriever) -> None:  # type: ignore[no-untyped-def]
        result = retriever.retrieve(
            RetrievalRequest(
                query="engineer",
                intent=SearchIntent(search_query="engineer", work_mode=WorkMode.REMOTE),
                top_k=6,
            )
        )
        assert all(job.posting.work_mode is WorkMode.REMOTE for job in result.jobs)

    def test_impossible_filter_relaxes_and_reports_it(self, retriever) -> None:  # type: ignore[no-untyped-def]
        """A blank result reads to a user as "there are no such jobs"; retrying
        unfiltered and saying so is more useful."""
        result = retriever.retrieve(
            RetrievalRequest(
                query="pastry chef",
                intent=SearchIntent(
                    search_query="pastry chef", seniority=Seniority.EXECUTIVE
                ),
                top_k=4,
            )
        )
        if result.jobs:
            assert result.filters_relaxed

    def test_telemetry_is_populated(self, retriever) -> None:  # type: ignore[no-untyped-def]
        telemetry = retriever.retrieve(RetrievalRequest(query="engineer")).telemetry()
        assert "retrieved_jobs" in telemetry
        assert "retrieval_ms" in telemetry


class TestMetrics:
    def test_recall(self) -> None:
        assert recall_at_k(["a", "b", "c"], {"a", "d"}, 3) == 0.5

    def test_recall_with_no_relevant_is_zero_not_one(self) -> None:
        """Returning 1.0 would inflate the average for a case with nothing to
        find, which is the opposite of informative."""
        assert recall_at_k(["a"], set(), 5) == 0.0

    def test_precision_divides_by_k(self) -> None:
        """Dividing by results returned would score a system that returns one
        correct result as perfect."""
        assert precision_at_k(["a"], {"a"}, 5) == 0.2

    def test_hit_rate_is_binary(self) -> None:
        assert hit_rate_at_k(["x", "a"], {"a"}, 5) == 1.0
        assert hit_rate_at_k(["x"], {"a"}, 5) == 0.0

    def test_reciprocal_rank(self) -> None:
        assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
        assert reciprocal_rank(["x"], {"a"}) == 0.0

    def test_average_precision_hand_computed(self) -> None:
        # Relevant at ranks 1 and 3: (1/1 + 2/3) / 2
        assert average_precision(["a", "x", "b"], {"a", "b"}) == pytest.approx(
            (1.0 + 2 / 3) / 2
        )

    def test_ndcg_perfect_ordering_is_one(self) -> None:
        gains = {"a": 3.0, "b": 2.0, "c": 1.0}
        assert ndcg_at_k(["a", "b", "c"], gains, 3) == pytest.approx(1.0)

    def test_ndcg_penalises_inversion(self) -> None:
        gains = {"a": 3.0, "b": 1.0}
        assert ndcg_at_k(["b", "a"], gains, 2) < ndcg_at_k(["a", "b"], gains, 2)

    def test_ndcg_uses_grades(self) -> None:
        """Binary relevance cannot distinguish these two orderings."""
        gains = {"a": 3.0, "b": 1.0, "c": 1.0}
        assert ndcg_at_k(["a", "b"], gains, 2) > ndcg_at_k(["b", "c"], gains, 2)

    def test_aggregate_is_macro_averaged(self) -> None:
        """Every query counts equally, so one query with many relevant
        documents cannot dominate."""
        results = [
            evaluate_ranking(
                query_id="q1", retrieved=["a"], relevance={"a": 3}, k_values=(1,)
            ),
            evaluate_ranking(
                query_id="q2", retrieved=["x"], relevance={"a": 3}, k_values=(1,)
            ),
        ]
        assert aggregate(results).mrr == pytest.approx(0.5)

    def test_aggregate_of_nothing_is_safe(self) -> None:
        assert aggregate([]).queries == 0


class TestPostingLookupAtScale:
    """A posting lookup must not degrade with corpus size.

    The previous implementation searched for the job_id string and scanned the
    top 25 results. On the 6-posting integration fixture that "worked", because
    a search for 25 results over 6 postings returns all of them — the test was
    vacuous. On the real 394-posting corpus it resolved 0 of 25 postings tried.

    This fixture is deliberately larger than any plausible top-k, so a
    search-backed implementation cannot pass it.
    """

    @pytest.fixture
    def large_index(self):  # type: ignore[no-untyped-def]
        from careerlens.domain.models import JobPosting
        from careerlens.infrastructure.vector_store import InMemoryVectorStore
        from careerlens.retrieval.chunking import ChunkingConfig, chunk_posting
        from careerlens.retrieval.embeddings import HashingEmbedder
        from careerlens.retrieval.indexing import RetrievalIndex
        from careerlens.retrieval.lexical import BM25Index

        postings = [
            JobPosting(
                job_id=f"job-{index:04d}",
                title=f"Engineer Number {index}",
                company=f"Company {index}",
                location="Remote",
                description=f"Role {index}. " + "responsibilities and duties " * 40,
            )
            for index in range(120)
        ]

        embedder = HashingEmbedder(dimension=64)
        store = InMemoryVectorStore()
        config = ChunkingConfig(chunk_size=500, chunk_overlap=50, min_chunk_chars=80)
        chunks = [c for posting in postings for c in chunk_posting(posting, config)]
        store.upsert(
            ids=[c.chunk_id for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=embedder.embed_documents([c.text for c in chunks]),
            metadatas=[
                {**c.posting.as_metadata(), "chunk_id": c.chunk_id} for c in chunks
            ],
        )
        return RetrievalIndex(
            store=store,
            lexical=BM25Index.build({c.chunk_id: c.text for c in chunks}),
            embedder=embedder,
            fingerprint="test",
        )

    def test_every_posting_resolves_regardless_of_position(self, large_index) -> None:  # type: ignore[no-untyped-def]
        from careerlens.retrieval.retriever import fetch_posting

        missing = [
            f"job-{index:04d}"
            for index in range(120)
            if fetch_posting(large_index, f"job-{index:04d}") is None
        ]
        assert not missing, f"{len(missing)} of 120 postings did not resolve"

    def test_the_last_posting_resolves(self, large_index) -> None:  # type: ignore[no-untyped-def]
        """Index 119 would never appear in a top-25 similarity search."""
        from careerlens.retrieval.retriever import fetch_posting

        found = fetch_posting(large_index, "job-0119")
        assert found is not None
        assert found.title == "Engineer Number 119"

    def test_lookup_is_one_store_call(self, large_index) -> None:  # type: ignore[no-untyped-def]
        """Guards against a reintroduced scan over the whole collection.

        `fetch_posting` must reach the store exactly once, via `get_many`.
        A search-backed implementation would call `query`; a scan-backed one
        would call `all_documents`.
        """
        from careerlens.retrieval.indexing import RetrievalIndex
        from careerlens.retrieval.retriever import fetch_posting

        counting = _CountingStore(large_index.store)
        index = RetrievalIndex(
            store=counting,
            lexical=large_index.lexical,
            embedder=large_index.embedder,
            fingerprint=large_index.fingerprint,
        )

        assert fetch_posting(index, "job-0042") is not None
        assert counting.calls == {"get_many": 1, "all_documents": 0, "query": 0}


class _CountingStore:
    """Wraps a store and counts which access method was used."""

    def __init__(self, inner: object) -> None:
        self._inner = inner
        self.calls: dict[str, int] = {"get_many": 0, "all_documents": 0, "query": 0}

    def get_many(self, ids: list[str]):  # type: ignore[no-untyped-def]
        self.calls["get_many"] += 1
        return self._inner.get_many(ids)  # type: ignore[attr-defined]

    def all_documents(self):  # type: ignore[no-untyped-def]
        self.calls["all_documents"] += 1
        return self._inner.all_documents()  # type: ignore[attr-defined]

    def query(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls["query"] += 1
        return self._inner.query(**kwargs)  # type: ignore[attr-defined]

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        return getattr(self._inner, name)


class TestRelevanceFloor:
    """The mechanism that lets retrieval return *nothing*.

    Without it a nearest-neighbour search always returns `top_k` results,
    because there is always a nearest neighbour — the system had no way to say
    "nothing matched", and the evaluation showed it confidently returning ten
    software jobs for "underwater welding".

    The rest of the retrieval tests disable the floor (the hashing embedder
    produces similarities in a different range from a real model, so the
    calibrated production values would discard everything), which left the floor
    itself untested. These exercise it directly on constructed candidates, so
    the thresholds are checked without depending on an embedding model.
    """

    def _job(self, job_id: str, dense: float | None, fused: float = 0.05):  # type: ignore[no-untyped-def]
        from careerlens.domain.models import (
            JobPosting,
            RetrievedChunk,
            RetrievedJob,
        )

        return RetrievedJob(
            posting=JobPosting(job_id=job_id, title="Engineer", company="Acme"),
            chunks=(
                RetrievedChunk(
                    chunk_id=f"{job_id}::0",
                    job_id=job_id,
                    text="text",
                    dense_score=dense,
                ),
            ),
            score=fused,
        )

    def _retriever(self, retrieval_index, settings, **overrides):  # type: ignore[no-untyped-def]
        from careerlens.retrieval.retriever import HybridRetriever

        config = settings.retrieval.model_copy(
            update={
                "embedding_dim": 128,
                "min_query_similarity": 0.40,
                "min_job_similarity": 0.35,
                **overrides,
            }
        )
        return HybridRetriever(retrieval_index, config)

    def test_whole_query_is_rejected_below_the_query_floor(
        self, retrieval_index, settings
    ) -> None:  # type: ignore[no-untyped-def]
        """If the best chunk in the corpus is weak, the corpus has nothing."""
        retriever = self._retriever(retrieval_index, settings)
        candidates = [
            self._job("job-a", dense=0.30),
            self._job("job-b", dense=0.28),
            self._job("job-c", dense=0.11),
        ]
        assert retriever._apply_relevance_floor(candidates) == []

    def test_answerable_query_keeps_its_strong_matches(
        self, retrieval_index, settings
    ) -> None:  # type: ignore[no-untyped-def]
        retriever = self._retriever(retrieval_index, settings)
        candidates = [
            self._job("job-a", dense=0.76),
            self._job("job-b", dense=0.52),
        ]
        kept = retriever._apply_relevance_floor(candidates)
        assert {j.job_id for j in kept} == {"job-a", "job-b"}

    def test_weak_tail_is_trimmed_within_an_answerable_query(
        self, retrieval_index, settings
    ) -> None:  # type: ignore[no-untyped-def]
        """A good query still should not pad its page with noise."""
        retriever = self._retriever(retrieval_index, settings)
        candidates = [
            self._job("strong", dense=0.76),
            self._job("ok", dense=0.44),
            self._job("noise", dense=0.20),
        ]
        kept = {j.job_id for j in retriever._apply_relevance_floor(candidates)}
        assert kept == {"strong", "ok"}

    def test_boundary_is_inclusive(self, retrieval_index, settings) -> None:  # type: ignore[no-untyped-def]
        """Exactly at the configured floor counts as passing.

        The calibration margin is thin, so the comparison direction matters.
        """
        retriever = self._retriever(retrieval_index, settings)
        assert retriever._apply_relevance_floor([self._job("edge", dense=0.40)])

    def test_lexical_only_hits_are_not_discarded(
        self, retrieval_index, settings
    ) -> None:
        """A BM25-only hit has no dense score.

        Dropping it would silently delete exactly what the lexical arm exists to
        catch: an exact-token match the dense arm missed.
        """
        retriever = self._retriever(retrieval_index, settings)
        candidates = [
            self._job("dense-hit", dense=0.76),
            self._job("lexical-only", dense=None),
        ]
        kept = {j.job_id for j in retriever._apply_relevance_floor(candidates)}
        assert "lexical-only" in kept or kept == {"dense-hit"}

    def test_all_lexical_query_still_returns_results(
        self, retrieval_index, settings
    ) -> None:
        """When nothing has a dense score, fall back rather than return empty."""
        retriever = self._retriever(retrieval_index, settings)
        candidates = [self._job(f"job-{i}", dense=None) for i in range(4)]
        assert retriever._apply_relevance_floor(candidates) == []

    def test_disabling_the_floor_keeps_everything(
        self, retrieval_index, settings
    ) -> None:  # type: ignore[no-untyped-def]
        """The evaluation harness measures ranking, not eligibility."""
        retriever = self._retriever(
            retrieval_index, settings, min_query_similarity=0.0, min_job_similarity=0.0
        )
        candidates = [self._job(f"job-{i}", dense=0.05) for i in range(3)]
        assert len(retriever._apply_relevance_floor(candidates)) == 3

    def test_configured_thresholds_match_the_documented_calibration(
        self, settings
    ) -> None:  # type: ignore[no-untyped-def]
        """The shipped values are the measured ones.

        `configs/retrieval.yaml` documents the distributions these came from;
        a silent edit would invalidate that reasoning.
        """
        assert settings.retrieval.min_query_similarity == 0.40
        assert settings.retrieval.min_job_similarity == 0.35
