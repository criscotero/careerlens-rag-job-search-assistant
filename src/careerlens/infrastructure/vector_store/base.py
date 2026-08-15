"""The vector-store interface.

An interface rather than direct Chroma calls, for one concrete reason: the test
suite and the fast unit tests run against `InMemoryVectorStore`, so retrieval
logic -- fusion, consolidation, filtering, reranking -- is tested without a
database on disk. That is also what keeps those tests in the tens of
milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """A chunk as held by the store, without any similarity score."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class VectorMatch:
    """One nearest-neighbour result."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    #: Similarity in [0, 1], higher is better. Stores that report a *distance*
    #: convert it here so callers never have to know which convention was used.
    score: float


@runtime_checkable
class VectorStore(Protocol):
    """Persistent nearest-neighbour index over chunk embeddings."""

    def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Insert or replace. Must be idempotent for a given id."""
        ...

    def query(
        self,
        *,
        embedding: list[float],
        limit: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        """Nearest neighbours, optionally restricted by a metadata filter."""
        ...

    def count(self) -> int: ...

    def reset(self) -> None:
        """Drop everything in the collection."""
        ...

    def get_fingerprint(self) -> str | None:
        """The build fingerprint stored with the collection, if any."""
        ...

    def set_fingerprint(self, fingerprint: str) -> None: ...

    def all_documents(self) -> dict[str, str]:
        """Every chunk id and text, for building the lexical index."""
        ...

    def get_many(self, ids: list[str]) -> dict[str, StoredChunk]:
        """Fetch text and metadata for specific chunk ids.

        Needed by the lexical retriever: BM25 returns ids only, and the payload
        has to come from somewhere. Fetching by id rather than scanning the whole
        collection keeps that lookup proportional to the candidate pool.
        """
        ...
