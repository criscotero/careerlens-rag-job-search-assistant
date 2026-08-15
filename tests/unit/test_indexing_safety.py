"""Index compatibility and build invariants.

The fingerprint check is the single most important safety property in the
retrieval layer, and until now it was documented but not tested. Changing the
embedding model without rebuilding produces a system that answers every question
confidently using neighbours computed in a *different vector space* — no error,
no warning, just silently meaningless results. That is the most dangerous
failure mode a RAG system has, because it looks like it works.
"""

from __future__ import annotations

import pytest

from careerlens.exceptions import IndexMismatchError, IndexUnavailableError
from careerlens.infrastructure.vector_store import InMemoryVectorStore
from careerlens.retrieval.chunking import ChunkingConfig, chunk_posting
from careerlens.retrieval.embeddings import HashingEmbedder
from careerlens.retrieval.indexing import BM25_FILENAME, build_index, open_index

pytestmark = pytest.mark.unit


@pytest.fixture
def hashing_settings(settings):  # type: ignore[no-untyped-def]
    """Settings whose declared dimension matches the injected test embedder."""
    overridden = settings.model_copy(deep=True)
    overridden.retrieval.embedding_dim = 128
    return overridden


@pytest.fixture
def embedder() -> HashingEmbedder:
    """Injected so these tests never download a model."""
    return HashingEmbedder(dimension=128)


def _populate(store: InMemoryVectorStore, postings, fingerprint: str) -> None:  # type: ignore[no-untyped-def]
    embedder = HashingEmbedder(dimension=128)
    config = ChunkingConfig(chunk_size=600, chunk_overlap=80, min_chunk_chars=100)
    chunks = [c for posting in postings for c in chunk_posting(posting, config)]
    store.upsert(
        ids=[c.chunk_id for c in chunks],
        texts=[c.text for c in chunks],
        embeddings=embedder.embed_documents([c.text for c in chunks]),
        metadatas=[{**c.posting.as_metadata(), "chunk_id": c.chunk_id} for c in chunks],
    )
    store.set_fingerprint(fingerprint)


class TestFingerprint:
    def test_fingerprint_covers_every_incompatible_change(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Anything that changes vector geometry or chunk boundaries."""
        baseline = settings.index_fingerprint

        for field, value in (
            ("embedding_model", "some-other-model"),
            ("embedding_dim", 768),
            ("distance", "l2"),
        ):
            changed = settings.model_copy(deep=True)
            setattr(changed.retrieval, field, value)
            assert changed.index_fingerprint != baseline, field

        for field, value in (("chunk_size", 800), ("chunk_overlap", 42)):
            changed = settings.model_copy(deep=True)
            setattr(changed.chunking, field, value)
            assert changed.index_fingerprint != baseline, field

    def test_fingerprint_ignores_compatible_changes(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Query-time knobs must not force a rebuild.

        Changing top-k or enabling reranking does not invalidate the vectors,
        and treating it as if it did would make every tuning experiment cost a
        full re-index.
        """
        baseline = settings.index_fingerprint
        changed = settings.model_copy(deep=True)
        changed.retrieval.top_k_jobs = 20
        changed.retrieval.rerank_enabled = True
        changed.retrieval.dense_candidates = 200
        assert changed.index_fingerprint == baseline

    def test_mismatched_fingerprint_refuses_to_serve(
        self, hashing_settings, postings, embedder
    ) -> None:  # type: ignore[no-untyped-def]
        """The guarantee: fatal, not a warning."""
        store = InMemoryVectorStore()
        _populate(store, postings, "built-with-a-different-model")

        with pytest.raises(IndexMismatchError) as excinfo:
            open_index(hashing_settings, store=store, embedder=embedder)
        assert "rebuild" in str(excinfo.value).lower()

    def test_matching_fingerprint_opens(
        self, hashing_settings, postings, embedder
    ) -> None:  # type: ignore[no-untyped-def]
        store = InMemoryVectorStore()
        _populate(store, postings, hashing_settings.index_fingerprint)
        index = open_index(hashing_settings, store=store, embedder=embedder)
        assert index.size > 0

    def test_unfingerprinted_index_opens_with_a_warning(
        self, hashing_settings, postings, embedder, caplog
    ) -> None:  # type: ignore[no-untyped-def]
        """An index predating fingerprinting.

        Refusing outright would be unhelpful; the operator can still verify
        compatibility by hand, so this warns loudly and proceeds.
        """
        import logging

        store = InMemoryVectorStore()
        _populate(store, postings, "")
        store._fingerprint = None

        with caplog.at_level(logging.WARNING):
            index = open_index(hashing_settings, store=store, embedder=embedder)
        assert index.size > 0
        assert any("unfingerprinted" in r.message for r in caplog.records)


class TestIndexAvailability:
    def test_empty_index_is_an_error_not_an_empty_result(
        self, hashing_settings, embedder
    ) -> None:  # type: ignore[no-untyped-def]
        """ "No results" and "no index" are different conditions.

        Conflating them would show users "nothing matched" for every query
        while the real problem is an unbuilt index.
        """
        with pytest.raises(IndexUnavailableError) as excinfo:
            open_index(hashing_settings, store=InMemoryVectorStore(), embedder=embedder)
        assert "make index" in str(excinfo.value)

    def test_missing_lexical_index_degrades_to_dense_only(
        self, hashing_settings, postings, embedder, caplog
    ) -> None:  # type: ignore[no-untyped-def]
        import logging

        store = InMemoryVectorStore()
        _populate(store, postings, hashing_settings.index_fingerprint)

        with caplog.at_level(logging.WARNING):
            index = open_index(hashing_settings, store=store, embedder=embedder)
        assert index.hybrid_available is False
        assert any("lexical_missing" in r.message for r in caplog.records)

    def test_missing_lexical_index_can_be_made_fatal(
        self, hashing_settings, postings, embedder
    ) -> None:  # type: ignore[no-untyped-def]
        """The evaluation harness needs hybrid or its numbers are not
        measuring the configured system."""
        store = InMemoryVectorStore()
        _populate(store, postings, hashing_settings.index_fingerprint)
        with pytest.raises(IndexUnavailableError):
            open_index(hashing_settings, store=store, require_hybrid=True)

    def test_stale_lexical_index_is_dropped(
        self, hashing_settings, postings, embedder, caplog
    ) -> None:  # type: ignore[no-untyped-def]
        """A BM25 index out of sync with the vectors returns dead chunk ids.

        Dense-only is degraded but correct; a stale lexical arm is not.
        """
        import logging

        from careerlens.retrieval.lexical import BM25Index

        store = InMemoryVectorStore()
        _populate(store, postings, hashing_settings.index_fingerprint)

        # Build a lexical index over a different, smaller document set.
        BM25Index.build({"stale::0": "some text that is no longer indexed"}).save(
            hashing_settings.index_dir / BM25_FILENAME
        )

        with caplog.at_level(logging.WARNING):
            index = open_index(hashing_settings, store=store, embedder=embedder)
        assert index.hybrid_available is False
        assert any("lexical_stale" in r.message for r in caplog.records)


class TestBuild:
    def test_build_stamps_the_fingerprint(
        self, hashing_settings, postings, embedder
    ) -> None:  # type: ignore[no-untyped-def]
        store = InMemoryVectorStore()
        result = build_index(
            postings,
            settings=hashing_settings,
            store=store,
            embedder=embedder,
            progress=False,
        )
        assert store.get_fingerprint() == hashing_settings.index_fingerprint
        assert result.chunks > 0
        assert result.postings == len(postings)

    def test_rebuild_is_idempotent(self, hashing_settings, postings, embedder) -> None:  # type: ignore[no-untyped-def]
        """Deterministic chunk ids make re-ingestion an upsert, not an append."""
        store = InMemoryVectorStore()
        first = build_index(
            postings,
            settings=hashing_settings,
            store=store,
            embedder=embedder,
            progress=False,
        )
        size_after_first = store.count()
        second = build_index(
            postings,
            settings=hashing_settings,
            store=store,
            embedder=embedder,
            progress=False,
        )
        assert store.count() == size_after_first
        assert second.chunks == first.chunks

    def test_building_nothing_is_an_error(self, hashing_settings, embedder) -> None:  # type: ignore[no-untyped-def]
        """Silently producing an empty index would surface much later."""
        with pytest.raises(IndexUnavailableError):
            build_index(
                [],
                settings=hashing_settings,
                store=InMemoryVectorStore(),
                embedder=embedder,
                progress=False,
            )

    def test_reset_clears_previous_content(
        self, hashing_settings, postings, embedder
    ) -> None:  # type: ignore[no-untyped-def]
        store = InMemoryVectorStore()
        build_index(
            postings,
            settings=hashing_settings,
            store=store,
            embedder=embedder,
            progress=False,
        )
        build_index(
            postings[:2],
            settings=hashing_settings,
            store=store,
            embedder=embedder,
            reset=True,
            progress=False,
        )
        remaining = {c.rsplit("::", 1)[0] for c in store.all_documents()}
        assert remaining == {p.job_id for p in postings[:2]}
