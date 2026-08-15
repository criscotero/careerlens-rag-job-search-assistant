"""Chunking.

Job postings have a recognisable shape: a short intro, then sections
("Responsibilities", "Requirements", "What we offer"), usually as bullet lists.
The chunker exploits that by splitting on the strongest available boundary
first -- blank lines, then bullet-list boundaries, then sentences, then
characters -- so a chunk tends to be a whole section rather than a fragment.

Two decisions worth stating:

**Size (1200 chars, ~300 tokens).** The previous pipeline used 500 characters,
which reliably split requirement lists mid-item; the generator then saw "5+
years of experience with" and nothing else. 1200 holds a typical requirements
section whole. It also sits under the embedding model's 256-word-piece window,
so nothing is silently truncated at embed time -- past that limit, a larger
chunk is not just diminishing returns, it is discarded text.

**Overlap (150 chars, 12.5%).** Enough that a requirement straddling a boundary
appears whole in one of the two chunks. Larger overlap inflates the index and
makes near-duplicate chunks compete for the same top-k slots.

`ChunkingConfig` is derived from `configs/retrieval.yaml`, and
`scripts/benchmark.py --sweep` re-measures retrieval quality across variants, so
these numbers are testable claims rather than preferences.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from careerlens.config import ChunkingSettings
from careerlens.domain.models import JobChunk, JobPosting

#: Boundary patterns, strongest first.
_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_LIST_ITEM_RE = re.compile(r"\n(?=- )")
_LINE_RE = re.compile(r"\n")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

_SPLITTERS: tuple[re.Pattern[str], ...] = (
    _PARAGRAPH_RE,
    _LIST_ITEM_RE,
    _LINE_RE,
    _SENTENCE_RE,
)


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    chunk_size: int = 1200
    chunk_overlap: int = 150
    min_chunk_chars: int = 200

    @classmethod
    def from_settings(cls, settings: ChunkingSettings) -> ChunkingConfig:
        return cls(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            min_chunk_chars=settings.min_chunk_chars,
        )


def split_text(text: str, config: ChunkingConfig) -> list[str]:
    """Split `text` into overlapping chunks on the best available boundary."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= config.chunk_size:
        return [text]

    pieces = _split_recursive(text, config.chunk_size, 0)
    return _merge_with_overlap(pieces, config)


def _split_recursive(text: str, limit: int, splitter_index: int) -> list[str]:
    """Break `text` into pieces no longer than `limit` where possible."""
    if len(text) <= limit:
        return [text]

    if splitter_index >= len(_SPLITTERS):
        # Every semantic boundary exhausted: hard-cut. Reached only by
        # pathological input such as a single unbroken 5000-character line.
        return [text[i : i + limit] for i in range(0, len(text), limit)]

    parts = [p for p in _SPLITTERS[splitter_index].split(text) if p.strip()]
    if len(parts) <= 1:
        return _split_recursive(text, limit, splitter_index + 1)

    resolved: list[str] = []
    for part in parts:
        if len(part) <= limit:
            resolved.append(part)
        else:
            resolved.extend(_split_recursive(part, limit, splitter_index + 1))
    return resolved


def _merge_with_overlap(pieces: list[str], config: ChunkingConfig) -> list[str]:
    """Pack pieces up to `chunk_size`, carrying `chunk_overlap` chars forward."""
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        candidate = f"{current}\n{piece}" if current else piece
        if len(candidate) <= config.chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = _tail(current, config.chunk_overlap)
            candidate = f"{current}\n{piece}" if current else piece
            if len(candidate) <= config.chunk_size:
                current = candidate
                continue
        # The piece alone exceeds the limit even with no carried context.
        current = piece

    if current:
        chunks.append(current)

    return _absorb_runts(chunks, config)


def _tail(text: str, overlap: int) -> str:
    """The last `overlap` characters, snapped to a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def _absorb_runts(chunks: list[str], config: ChunkingConfig) -> list[str]:
    """Fold a too-short trailing chunk into its predecessor.

    A 40-character final chunk ("Apply today!") is its own index entry competing
    for retrieval slots while containing nothing. Merging it back is strictly
    better even if the result slightly exceeds `chunk_size`.
    """
    if len(chunks) < 2:
        return chunks
    result = list(chunks)
    if len(result[-1]) < config.min_chunk_chars:
        tail = result.pop()
        result[-1] = f"{result[-1]}\n{tail}"
    return result


def chunk_posting(posting: JobPosting, config: ChunkingConfig) -> list[JobChunk]:
    """Split one posting into indexed chunks.

    Every chunk is prefixed with the posting's title and company. Without that,
    a chunk containing only a benefits list is unretrievable by role name and
    unreadable out of context -- and since chunks are what the generator sees,
    the header is also what lets it attribute a fact to the right posting.

    Chunk ids are deterministic (`{job_id}::{ordinal}`), which is what makes
    re-ingestion an upsert rather than an append.
    """
    body = posting.description.strip()
    if not body:
        return []

    header = _header_for(posting)
    # Reserve room for the header so a chunk plus its header still fits.
    body_config = ChunkingConfig(
        chunk_size=max(config.min_chunk_chars, config.chunk_size - len(header)),
        chunk_overlap=config.chunk_overlap,
        min_chunk_chars=config.min_chunk_chars,
    )

    return [
        JobChunk(
            chunk_id=f"{posting.job_id}::{ordinal}",
            job_id=posting.job_id,
            ordinal=ordinal,
            text=f"{header}{piece.strip()}",
            posting=posting,
        )
        for ordinal, piece in enumerate(split_text(body, body_config))
        if piece.strip()
    ]


def _header_for(posting: JobPosting) -> str:
    """Compact provenance line prepended to every chunk."""
    bits = [posting.title]
    if posting.company:
        bits.append(f"at {posting.company}")
    if posting.location:
        bits.append(f"({posting.location})")
    return " ".join(bits) + "\n"
