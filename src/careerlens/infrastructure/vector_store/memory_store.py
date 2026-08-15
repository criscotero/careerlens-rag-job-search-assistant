"""In-memory vector store.

Backs unit tests and the fast integration suite. It implements the same
`VectorStore` protocol as Chroma, including metadata filtering with the subset
of Mongo-style operators the retriever actually emits (`$eq`, `$in`, `$and`,
`$or`), so filter logic is exercised for real rather than stubbed out.

Brute-force cosine over every vector. That is O(n) per query and entirely fine
for the hundreds of chunks a test fixture holds; it is not, and is not meant to
be, a production index.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from careerlens.infrastructure.vector_store.base import StoredChunk, VectorMatch


@dataclass(slots=True)
class _Entry:
    chunk_id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


@dataclass(slots=True)
class InMemoryVectorStore:
    """Dict-backed nearest-neighbour store."""

    _entries: dict[str, _Entry] = field(default_factory=dict)
    _fingerprint: str | None = None

    def upsert(
        self,
        *,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for chunk_id, text, embedding, metadata in zip(
            ids, texts, embeddings, metadatas, strict=True
        ):
            self._entries[chunk_id] = _Entry(
                chunk_id=chunk_id,
                text=text,
                embedding=list(embedding),
                metadata=dict(metadata),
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
        scored: list[tuple[float, _Entry]] = []
        for entry in self._entries.values():
            if where and not _matches_filter(entry.metadata, where):
                continue
            scored.append((_cosine(embedding, entry.embedding), entry))

        # Tie-break on chunk_id so results are stable across runs, which matters
        # for tests asserting on ordering.
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [
            VectorMatch(
                chunk_id=entry.chunk_id,
                text=entry.text,
                metadata=dict(entry.metadata),
                score=max(0.0, min(1.0, (score + 1.0) / 2.0)),
            )
            for score, entry in scored[:limit]
        ]

    def count(self) -> int:
        return len(self._entries)

    def reset(self) -> None:
        self._entries.clear()
        self._fingerprint = None

    def get_fingerprint(self) -> str | None:
        return self._fingerprint

    def set_fingerprint(self, fingerprint: str) -> None:
        self._fingerprint = fingerprint

    def all_documents(self) -> dict[str, str]:
        return {entry.chunk_id: entry.text for entry in self._entries.values()}

    def get_many(self, ids: list[str]) -> dict[str, StoredChunk]:
        result: dict[str, StoredChunk] = {}
        for chunk_id in ids:
            entry = self._entries.get(chunk_id)
            if entry is not None:
                result[chunk_id] = StoredChunk(
                    chunk_id=entry.chunk_id,
                    text=entry.text,
                    metadata=dict(entry.metadata),
                )
        return result


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _matches_filter(metadata: dict[str, Any], where: dict[str, Any]) -> bool:
    """Evaluate the operator subset the retriever emits."""
    for key, condition in where.items():
        if key == "$and":
            if not all(_matches_filter(metadata, sub) for sub in condition):
                return False
            continue
        if key == "$or":
            if not any(_matches_filter(metadata, sub) for sub in condition):
                return False
            continue

        value = metadata.get(key)
        if isinstance(condition, dict):
            for operator, operand in condition.items():
                if operator == "$eq" and value != operand:
                    return False
                if operator == "$ne" and value == operand:
                    return False
                if operator == "$in" and value not in operand:
                    return False
                if operator == "$nin" and value in operand:
                    return False
                if operator == "$gte" and not _numeric_compare(value, operand, "gte"):
                    return False
                if operator == "$lte" and not _numeric_compare(value, operand, "lte"):
                    return False
        elif value != condition:
            return False
    return True


def _numeric_compare(value: Any, operand: Any, op: str) -> bool:
    try:
        left, right = float(value), float(operand)
    except (TypeError, ValueError):
        return False
    return left >= right if op == "gte" else left <= right
