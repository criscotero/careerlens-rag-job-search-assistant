"""Index construction.

Builds both indexes the retriever needs -- the vector index and the BM25 index --
from one pass over the corpus, and stamps the vector collection with a
fingerprint describing how it was built.

The fingerprint is the important part. It covers the embedding model, the vector
dimension, the distance metric, and the chunking parameters. `open_index()`
checks it before serving a query and refuses to run against a mismatch. Without
that check, changing `embedding_model` in config produces a system that answers
every question confidently using nearest neighbours computed in a different
vector space -- no error, no warning, just silently meaningless results. That is
the most dangerous failure mode a RAG system has, because it looks like it works.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from careerlens.config import Settings
from careerlens.domain.models import JobChunk, JobPosting
from careerlens.exceptions import IndexMismatchError, IndexUnavailableError
from careerlens.infrastructure.vector_store import ChromaVectorStore, VectorStore
from careerlens.observability import get_logger, span
from careerlens.retrieval.chunking import ChunkingConfig, chunk_posting
from careerlens.retrieval.embeddings import (
    EmbeddingModel,
    embed_in_batches,
    get_embedder,
)
from careerlens.retrieval.lexical import BM25Index

log = get_logger(__name__)

#: Filename of the lexical index, stored beside the vector index so the two
#: cannot be separated or get out of sync with each other.
BM25_FILENAME = "bm25.index"


@dataclass(slots=True)
class IndexBuildResult:
    postings: int
    chunks: int
    duration_s: float
    fingerprint: str
    chunks_per_posting: float

    def summary(self) -> dict[str, Any]:
        return {
            "postings": self.postings,
            "chunks": self.chunks,
            "chunks_per_posting": round(self.chunks_per_posting, 2),
            "duration_s": round(self.duration_s, 2),
            "fingerprint": self.fingerprint,
        }


@dataclass(slots=True)
class RetrievalIndex:
    """The two indexes plus the embedder, opened together."""

    store: VectorStore
    lexical: BM25Index | None
    embedder: EmbeddingModel
    #: The fingerprint this index is required to have, i.e. the one derived
    #: from the running configuration.
    fingerprint: str
    #: What was actually stamped on the collection, or None for an index built
    #: before fingerprinting. Kept separate so diagnostics can tell the two
    #: apart -- comparing `fingerprint` against the configuration is
    #: tautological, since `open_index` sets it from the configuration.
    stored_fingerprint: str | None = None

    @property
    def size(self) -> int:
        return self.store.count()

    @property
    def hybrid_available(self) -> bool:
        return self.lexical is not None and self.lexical.size > 0


def build_index(
    postings: list[JobPosting],
    *,
    settings: Settings,
    store: VectorStore | None = None,
    embedder: EmbeddingModel | None = None,
    reset: bool = False,
    progress: bool = True,
) -> IndexBuildResult:
    """Chunk, embed, and write both indexes.

    `store` and `embedder` are injectable for the same reason: it lets the test
    suite exercise the real build and open paths without downloading a model or
    touching disk, so the fingerprint and idempotency guarantees are verified
    rather than assumed.
    """
    started = time.perf_counter()
    fingerprint = settings.index_fingerprint

    # Validate before loading the embedding model: it costs seconds and a few
    # hundred megabytes, and an empty corpus is knowable without it.
    if not postings:
        raise IndexUnavailableError("Nothing to index: the corpus is empty")

    embedder = embedder or get_embedder(settings.retrieval)

    target = store or ChromaVectorStore(
        directory=settings.index_dir,
        collection=settings.retrieval.collection,
        distance=settings.retrieval.distance,
        fingerprint=fingerprint,
    )
    if reset:
        log.info("index.reset", collection=settings.retrieval.collection)
        target.reset()

    chunk_config = ChunkingConfig.from_settings(settings.chunking)
    chunks: list[JobChunk] = []
    with span("index.chunk", postings=len(postings)):
        for posting in postings:
            chunks.extend(chunk_posting(posting, chunk_config))

    if not chunks:
        raise IndexUnavailableError(
            "Nothing to index: the corpus produced no chunks",
            postings=len(postings),
        )

    log.info(
        "index.chunked",
        postings=len(postings),
        chunks=len(chunks),
        chunks_per_posting=round(len(chunks) / len(postings), 2),
    )

    with span("index.embed", chunks=len(chunks)):
        vectors = embed_in_batches(
            embedder,
            [chunk.text for chunk in chunks],
            batch_size=settings.retrieval.embedding_batch_size,
            progress=progress,
        )

    with span("index.write", chunks=len(chunks)):
        batch = 500
        for offset in range(0, len(chunks), batch):
            window = chunks[offset : offset + batch]
            target.upsert(
                ids=[c.chunk_id for c in window],
                texts=[c.text for c in window],
                embeddings=vectors[offset : offset + batch],
                metadatas=[_chunk_metadata(c) for c in window],
            )

    target.set_fingerprint(fingerprint)

    with span("index.lexical", chunks=len(chunks)):
        lexical = BM25Index.build({c.chunk_id: c.text for c in chunks})
        lexical.save(settings.index_dir / BM25_FILENAME)

    duration = time.perf_counter() - started
    result = IndexBuildResult(
        postings=len(postings),
        chunks=len(chunks),
        duration_s=duration,
        fingerprint=fingerprint,
        chunks_per_posting=len(chunks) / len(postings),
    )
    log.info("index.built", **result.summary())
    return result


def _chunk_metadata(chunk: JobChunk) -> dict[str, Any]:
    """Metadata stored with a chunk.

    The posting's filterable fields are denormalised onto every chunk because
    the vector store filters at chunk granularity -- there is no join. The
    duplication costs a few hundred bytes per chunk and is what makes
    "senior remote roles only" a pre-filter rather than a post-hoc discard that
    would silently shrink top-k.
    """
    return {
        **chunk.posting.as_metadata(),
        "chunk_id": chunk.chunk_id,
        "chunk_ordinal": chunk.ordinal,
    }


def open_index(
    settings: Settings,
    *,
    store: VectorStore | None = None,
    embedder: EmbeddingModel | None = None,
    require_hybrid: bool = False,
) -> RetrievalIndex:
    """Open both indexes for querying, verifying the fingerprint.

    Raises `IndexMismatchError` when the stored fingerprint differs from the
    current configuration. That is deliberately fatal: the alternative is
    answering with neighbours from an incompatible vector space.
    """
    expected = settings.index_fingerprint
    target = store or ChromaVectorStore(
        directory=settings.index_dir,
        collection=settings.retrieval.collection,
        distance=settings.retrieval.distance,
    )

    if target.count() == 0:
        raise IndexUnavailableError(
            "The job index is empty",
            collection=settings.retrieval.collection,
            path=str(settings.index_dir),
            hint="Build it with `make index`.",
        )

    stored = target.get_fingerprint()
    if stored is not None and stored != expected:
        raise IndexMismatchError(
            "The index was built with a different configuration",
            stored=stored,
            expected=expected,
            hint="Rebuild it with `make index-reset`.",
        )
    if stored is None:
        # An index predating fingerprinting. Refusing outright would be
        # unhelpful; a loud warning plus a documented rebuild path is the right
        # balance, since the operator can still verify compatibility by hand.
        log.warning(
            "index.unfingerprinted",
            expected=expected,
            hint="Rebuild with `make index-reset` to enable compatibility checks.",
        )

    lexical = BM25Index.load(settings.index_dir / BM25_FILENAME)
    if lexical is None:
        if require_hybrid:
            raise IndexUnavailableError(
                "The lexical index is missing",
                path=str(settings.index_dir / BM25_FILENAME),
                hint="Rebuild with `make index`.",
            )
        log.warning(
            "index.lexical_missing",
            path=str(settings.index_dir / BM25_FILENAME),
            impact="Falling back to dense-only retrieval.",
        )
    elif lexical.size != target.count():
        # The two indexes drifted: rebuilt vectors without rebuilding BM25, or
        # vice versa. Dense-only is degraded but correct; a stale lexical index
        # would return ids that no longer exist.
        log.warning(
            "index.lexical_stale",
            lexical_chunks=lexical.size,
            vector_chunks=target.count(),
            impact="Falling back to dense-only retrieval.",
        )
        lexical = None

    return RetrievalIndex(
        store=target,
        lexical=lexical,
        embedder=embedder or get_embedder(settings.retrieval),
        fingerprint=expected,
        stored_fingerprint=stored,
    )


def index_exists(settings: Settings) -> bool:
    """Cheap check used by health probes and the UI, never raising."""
    try:
        directory: Path = settings.index_dir
        if not directory.is_dir():
            return False
        store = ChromaVectorStore(
            directory=directory,
            collection=settings.retrieval.collection,
            distance=settings.retrieval.distance,
        )
        return store.count() > 0
    except Exception:
        return False
