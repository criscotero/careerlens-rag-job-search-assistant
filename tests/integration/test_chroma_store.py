"""The real Chroma store.

Everything else in the suite runs against `InMemoryVectorStore`, which keeps the
tests fast but means the actual persistence layer was only ever exercised by
`make index` and the evaluation scripts. Those catch a total failure; they do not
catch a filter that silently matches nothing or a fingerprint that does not
survive a reopen.

These use a temporary directory and a hashing embedder, so they are real but
still take about a second.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from careerlens.domain.models import Seniority, WorkMode
from careerlens.infrastructure.vector_store import ChromaVectorStore
from careerlens.retrieval.chunking import ChunkingConfig, chunk_posting
from careerlens.retrieval.embeddings import HashingEmbedder

pytestmark = pytest.mark.integration


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimension=64)


@pytest.fixture
def store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(
        directory=tmp_path / "chroma", collection="test_postings", distance="cosine"
    )


@pytest.fixture
def populated(store: ChromaVectorStore, postings, embedder):  # type: ignore[no-untyped-def]
    config = ChunkingConfig(chunk_size=600, chunk_overlap=80, min_chunk_chars=100)
    chunks = [c for posting in postings for c in chunk_posting(posting, config)]
    store.upsert(
        ids=[c.chunk_id for c in chunks],
        texts=[c.text for c in chunks],
        embeddings=embedder.embed_documents([c.text for c in chunks]),
        metadatas=[
            {
                **c.posting.as_metadata(),
                "chunk_id": c.chunk_id,
                "chunk_ordinal": c.ordinal,
            }
            for c in chunks
        ],
    )
    return store, chunks


class TestPersistence:
    def test_upsert_then_count(self, populated) -> None:  # type: ignore[no-untyped-def]
        store, chunks = populated
        assert store.count() == len(chunks)

    def test_upsert_is_idempotent(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        """Deterministic chunk ids must make a re-index an upsert.

        If this appended instead, every rebuild would double the index and
        retrieval would return the same posting several times.
        """
        store, chunks = populated
        before = store.count()
        store.upsert(
            ids=[c.chunk_id for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=embedder.embed_documents([c.text for c in chunks]),
            metadatas=[
                {**c.posting.as_metadata(), "chunk_id": c.chunk_id} for c in chunks
            ],
        )
        assert store.count() == before

    def test_data_survives_reopening(self, tmp_path, postings, embedder) -> None:  # type: ignore[no-untyped-def]
        directory = tmp_path / "chroma"
        config = ChunkingConfig(chunk_size=600, chunk_overlap=80, min_chunk_chars=100)
        chunks = [c for posting in postings for c in chunk_posting(posting, config)]

        first = ChromaVectorStore(directory=directory, collection="jobs")
        first.upsert(
            ids=[c.chunk_id for c in chunks],
            texts=[c.text for c in chunks],
            embeddings=embedder.embed_documents([c.text for c in chunks]),
            metadatas=[
                {**c.posting.as_metadata(), "chunk_id": c.chunk_id} for c in chunks
            ],
        )
        first.set_fingerprint("fingerprint-v1")

        reopened = ChromaVectorStore(directory=directory, collection="jobs")
        assert reopened.count() == len(chunks)
        assert reopened.get_fingerprint() == "fingerprint-v1"

    def test_reset_empties_the_collection(self, populated) -> None:  # type: ignore[no-untyped-def]
        store, _ = populated
        store.reset()
        assert store.count() == 0

    def test_empty_upsert_is_a_no_op(self, store: ChromaVectorStore) -> None:
        store.upsert(ids=[], texts=[], embeddings=[], metadatas=[])
        assert store.count() == 0

    def test_mismatched_argument_lengths_are_rejected(
        self, store: ChromaVectorStore
    ) -> None:
        with pytest.raises(ValueError, match="same length"):
            store.upsert(
                ids=["a", "b"], texts=["x"], embeddings=[[0.1]], metadatas=[{}]
            )


class TestQuerying:
    def test_query_returns_similarity_not_distance(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        """Callers must never have to know which convention the store used."""
        store, _ = populated
        matches = store.query(embedding=embedder.embed_query("kubernetes"), limit=5)
        assert matches
        assert all(0.0 <= m.score <= 1.0 for m in matches)
        # Higher is better, so results must arrive in descending score order.
        assert [m.score for m in matches] == sorted(
            (m.score for m in matches), reverse=True
        )

    def test_query_respects_limit(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        store, _ = populated
        assert (
            len(store.query(embedding=embedder.embed_query("engineer"), limit=2)) <= 2
        )

    def test_zero_limit_returns_nothing(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        store, _ = populated
        assert store.query(embedding=embedder.embed_query("engineer"), limit=0) == []

    def test_metadata_is_returned_intact(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        """Retrieval reconstructs postings from this; a dropped field means a
        result card with an empty title."""
        store, _ = populated
        match = store.query(embedding=embedder.embed_query("engineer"), limit=1)[0]
        for key in ("job_id", "title", "company", "seniority", "work_mode"):
            assert key in match.metadata


class TestMetadataFiltering:
    """Pre-filtering is load-bearing: post-filtering silently shrinks top-k."""

    def test_equality_filter(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        store, _ = populated
        matches = store.query(
            embedding=embedder.embed_query("engineer"),
            limit=20,
            where={"work_mode": {"$eq": str(WorkMode.REMOTE)}},
        )
        assert matches
        assert all(m.metadata["work_mode"] == "remote" for m in matches)

    def test_in_filter(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        allowed = [str(Seniority.SENIOR), str(Seniority.UNKNOWN)]
        store, _ = populated
        matches = store.query(
            embedding=embedder.embed_query("engineer"),
            limit=20,
            where={"seniority": {"$in": allowed}},
        )
        assert all(m.metadata["seniority"] in allowed for m in matches)

    def test_conjunction_filter(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        store, _ = populated
        matches = store.query(
            embedding=embedder.embed_query("engineer"),
            limit=20,
            where={
                "$and": [
                    {"work_mode": {"$eq": str(WorkMode.REMOTE)}},
                    {"employment_type": {"$eq": "full_time"}},
                ]
            },
        )
        for match in matches:
            assert match.metadata["work_mode"] == "remote"
            assert match.metadata["employment_type"] == "full_time"

    def test_filter_matching_nothing_returns_empty(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        """Which is what triggers the retriever's filter-relaxation path."""
        store, _ = populated
        assert (
            store.query(
                embedding=embedder.embed_query("engineer"),
                limit=20,
                where={"seniority": {"$eq": "nonexistent-level"}},
            )
            == []
        )


class TestKeyLookup:
    def test_get_many_returns_requested_chunks(self, populated) -> None:  # type: ignore[no-untyped-def]
        store, chunks = populated
        wanted = [c.chunk_id for c in chunks[:3]]
        found = store.get_many(wanted)
        assert set(found) == set(wanted)
        assert all(found[cid].text for cid in wanted)

    def test_get_many_ignores_unknown_ids(self, populated) -> None:  # type: ignore[no-untyped-def]
        """Which is what makes probing a range of ordinals a safe lookup."""
        store, chunks = populated
        found = store.get_many([chunks[0].chunk_id, "job-nonexistent::0"])
        assert set(found) == {chunks[0].chunk_id}

    def test_get_many_with_no_ids(self, populated) -> None:  # type: ignore[no-untyped-def]
        store, _ = populated
        assert store.get_many([]) == {}

    def test_all_documents_covers_the_collection(self, populated) -> None:  # type: ignore[no-untyped-def]
        store, chunks = populated
        assert set(store.all_documents()) == {c.chunk_id for c in chunks}


class TestFingerprint:
    def test_absent_by_default(self, store: ChromaVectorStore) -> None:
        assert store.get_fingerprint() is None

    def test_round_trips(self, store: ChromaVectorStore) -> None:
        store.set_fingerprint("all-MiniLM-L6-v2|dim=384|v2")
        assert store.get_fingerprint() == "all-MiniLM-L6-v2|dim=384|v2"

    def test_can_be_overwritten_on_rebuild(self, store: ChromaVectorStore) -> None:
        store.set_fingerprint("old")
        store.set_fingerprint("new")
        assert store.get_fingerprint() == "new"


class TestDistanceConversion:
    """Distance-to-similarity conversion, per space.

    Every threshold in `configs/retrieval.yaml` is calibrated against cosine
    similarity, so this conversion has to produce that regardless of which
    space the collection uses. Getting it wrong is silent: results still rank
    correctly and only the absolute values shift, which invalidates the
    relevance floor without failing anything.

    This was hard-coded to the L2 formula and was correct only because a defect
    in `reset()` dropped the distance metadata and left Chroma on its L2
    default. Fixing that made it wrong for the configured space.
    """

    @pytest.mark.parametrize(
        ("cosine_similarity", "space", "distance"),
        [
            # cosine space: Chroma returns 1 - cos
            (1.0, "cosine", 0.0),
            (0.5, "cosine", 0.5),
            (0.0, "cosine", 1.0),
            # l2 space on normalised vectors: Chroma returns 2 - 2cos
            (1.0, "l2", 0.0),
            (0.5, "l2", 1.0),
            (0.0, "l2", 2.0),
        ],
    )
    def test_recovers_cosine_similarity(
        self, cosine_similarity: float, space: str, distance: float
    ) -> None:
        from careerlens.infrastructure.vector_store.chroma_store import (
            distance_to_similarity,
        )

        assert distance_to_similarity(distance, space) == pytest.approx(
            cosine_similarity
        )

    def test_clamps_floating_point_overshoot(self) -> None:
        from careerlens.infrastructure.vector_store.chroma_store import (
            distance_to_similarity,
        )

        assert distance_to_similarity(-1e-9, "cosine") <= 1.0
        assert distance_to_similarity(2.0000001, "cosine") >= 0.0

    def test_identical_text_scores_near_one(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        """End-to-end sanity: querying a chunk with its own text.

        A wrong conversion shows up here as ~0.75 instead of ~1.0.
        """
        store, chunks = populated
        target = chunks[0]
        match = store.query(embedding=embedder.embed_query(target.text), limit=1)[0]
        assert match.score > 0.95

    def test_unrelated_text_scores_low(self, populated, embedder) -> None:  # type: ignore[no-untyped-def]
        store, _ = populated
        match = store.query(
            embedding=embedder.embed_query("sourdough bread fermentation schedule"),
            limit=1,
        )[0]
        assert match.score < 0.6
