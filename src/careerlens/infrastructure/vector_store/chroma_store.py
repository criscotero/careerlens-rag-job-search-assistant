"""Chroma-backed vector store.

Chroma rather than a hosted vector database because the corpus is thousands of
postings on one node with no multi-tenancy and no write concurrency. It runs
embedded, persists to a directory, needs no server, and makes a clean checkout
reproducible with one command. Reaching for pgvector or a managed service here
would add operational surface with nothing to show for it; the seam to swap in
one of those is the `VectorStore` protocol. See docs/decisions/0005.

Embeddings are computed by *us* and passed in, rather than letting Chroma call
an embedding function it owns. That keeps one code path for embedding (the same
one the evaluation harness uses) and makes the index's provenance explicit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from careerlens.exceptions import IndexUnavailableError
from careerlens.infrastructure.vector_store.base import StoredChunk, VectorMatch
from careerlens.observability import get_logger

log = get_logger(__name__)

#: Key under which the build fingerprint is stored in collection metadata.
_FINGERPRINT_KEY = "careerlens_fingerprint"
#: Chroma's distance-function key.
_SPACE_KEY = "hnsw:space"
#: Metadata keys Chroma refuses to accept in `modify()`, even unchanged.
_IMMUTABLE_METADATA_KEYS = frozenset({_SPACE_KEY})


class ChromaVectorStore:
    """Persistent collection of job-posting chunks."""

    def __init__(
        self,
        *,
        directory: Path,
        collection: str,
        distance: str = "cosine",
        fingerprint: str | None = None,
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        directory.mkdir(parents=True, exist_ok=True)
        self._directory = directory
        self._collection_name = collection
        self._distance = distance

        try:
            self._client = chromadb.PersistentClient(
                path=str(directory),
                settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
            )
        except Exception as exc:
            raise IndexUnavailableError(
                "Could not open the Chroma index directory", path=str(directory)
            ) from exc

        metadata: dict[str, Any] = {_SPACE_KEY: distance}
        if fingerprint:
            metadata[_FINGERPRINT_KEY] = fingerprint

        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata=metadata,
            # We supply vectors ourselves; None prevents Chroma from silently
            # embedding with its own default model.
            embedding_function=None,
        )

    # ------------------------------------------------------------------ #
    def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        if not (len(ids) == len(texts) == len(embeddings) == len(metadatas)):
            raise ValueError("upsert arguments must be the same length")
        # Upsert, not add: deterministic chunk ids mean re-ingesting the same
        # corpus replaces rows instead of duplicating them.
        self._collection.upsert(
            ids=ids,
            documents=texts,
            # chromadb's stubs accept a narrower embedding/metadata type
            # than the equivalent runtime value we hold here.
            embeddings=embeddings,  # type: ignore[arg-type]
            metadatas=metadatas,  # type: ignore[arg-type]
        )

    def query(
        self,
        *,
        embedding: list[float],
        limit: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorMatch]:
        if limit <= 0:
            return []
        try:
            result = self._collection.query(
                query_embeddings=[embedding],  # type: ignore[arg-type]
                n_results=limit,
                where=where or None,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise IndexUnavailableError(
                "Vector query failed", collection=self._collection_name
            ) from exc

        return _to_matches(result, self._distance)

    def count(self) -> int:
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    def reset(self) -> None:
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            # Recreate with the same distance metric. Dropping it here would
            # silently rebuild the collection with Chroma's default (L2) while
            # every query still assumed cosine.
            metadata={_SPACE_KEY: self._distance},
            embedding_function=None,
        )

    # ------------------------------------------------------------------ #
    def get_fingerprint(self) -> str | None:
        metadata = self._collection.metadata or {}
        value = metadata.get(_FINGERPRINT_KEY)
        return str(value) if value is not None else None

    def set_fingerprint(self, fingerprint: str) -> None:
        """Stamp the build fingerprint onto the collection.

        `hnsw:space` must be stripped before calling `modify()`. Chroma treats
        its presence as an attempt to change the distance function and rejects
        the whole call, even when the value is unchanged — so echoing the
        collection's own metadata back at it raises.

        That defect made `make index` fail outright on a fresh checkout, and it
        hid behind `--reset`: resetting recreated the collection without
        metadata, so the subsequent `modify()` happened to succeed. The
        documented first-run path was the broken one.
        """
        metadata = {
            key: value
            for key, value in (self._collection.metadata or {}).items()
            if key not in _IMMUTABLE_METADATA_KEYS
        }
        metadata[_FINGERPRINT_KEY] = fingerprint
        # The distance is recorded in the fingerprint itself, so losing the
        # `hnsw:space` key here does not lose the information -- and the space
        # is fixed inside the HNSW index at creation regardless of metadata.
        self._collection.modify(metadata=metadata)

    def all_documents(self) -> dict[str, str]:
        """Every chunk, paged.

        Chroma's `get()` materialises the whole page in memory, so this pages
        rather than asking for everything at once.
        """
        documents: dict[str, str] = {}
        total = self.count()
        page = 2000
        for offset in range(0, total, page):
            batch = self._collection.get(
                limit=page,
                offset=offset,
                include=["documents"],
            )
            ids = batch.get("ids") or []
            texts = batch.get("documents") or []
            for chunk_id, text in zip(ids, texts, strict=False):
                documents[str(chunk_id)] = str(text or "")
        return documents

    def get_many(self, ids: list[str]) -> dict[str, StoredChunk]:
        if not ids:
            return {}
        try:
            batch = self._collection.get(
                ids=ids,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            raise IndexUnavailableError(
                "Chunk lookup failed", collection=self._collection_name
            ) from exc

        found = batch.get("ids") or []
        texts = batch.get("documents") or []
        metadatas = batch.get("metadatas") or []
        return {
            str(chunk_id): StoredChunk(
                chunk_id=str(chunk_id),
                text=str(texts[index]) if index < len(texts) else "",
                metadata=dict(metadatas[index] or {}) if index < len(metadatas) else {},
            )
            for index, chunk_id in enumerate(found)
        }


def distance_to_similarity(distance: float, space: str) -> float:
    """Convert a Chroma distance into cosine similarity in [0, 1].

    Every threshold in `configs/retrieval.yaml` is calibrated against *cosine
    similarity*, so this has to produce that regardless of which space the
    collection uses. The conversion differs per space and getting it wrong is
    silent -- results still rank correctly, only the absolute values shift,
    which quietly invalidates the relevance floor.

    * ``cosine``: Chroma returns ``1 - cos``, so similarity is ``1 - distance``.
    * ``l2``: on normalised vectors Chroma returns squared L2 = ``2 - 2cos``,
      so similarity is ``1 - distance / 2``.
    * ``ip``: on normalised vectors the inner product *is* cosine, and Chroma
      negates it.

    This was previously hard-coded to the ``l2`` formula, which was correct only
    because a defect in `reset()` dropped the distance metadata and left Chroma
    on its L2 default. Fixing that made the formula wrong for the space actually
    configured, and shifted every measured similarity -- "underwater welding"
    went from 0.37 to 0.69, straight through the relevance floor.
    """
    if space == "cosine":
        similarity = 1.0 - distance
    elif space == "ip":
        similarity = -distance
    else:  # l2, squared, on normalised vectors
        similarity = 1.0 - distance / 2.0
    # Clamp: floating-point error occasionally yields a hair outside the range.
    return max(0.0, min(1.0, similarity))


def _to_matches(result: Any, space: str) -> list[VectorMatch]:
    """Flatten Chroma's batched response and convert distance to similarity."""
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    matches: list[VectorMatch] = []
    for index, chunk_id in enumerate(ids):
        distance = float(distances[index]) if index < len(distances) else 1.0
        matches.append(
            VectorMatch(
                chunk_id=str(chunk_id),
                text=str(documents[index]) if index < len(documents) else "",
                metadata=dict(metadatas[index] or {}) if index < len(metadatas) else {},
                score=distance_to_similarity(distance, space),
            )
        )
    return matches
