"""BM25 lexical retrieval.

Dense retrieval alone is a poor fit for this corpus. Job search is full of exact
tokens that carry enormous signal and that a 384-dimensional sentence embedding
blurs together: "PostgreSQL" and "MySQL" sit close in embedding space and are
completely different requirements; "Kubernetes", "Series B", "TS/SCI clearance"
and a specific company name are all things a user searches for literally. BM25
gets those exactly right and is nearly free to compute.

Implemented directly rather than pulled from a library. It is ~80 lines of
well-specified arithmetic, and owning it means the tokenizer matches the one
used elsewhere in the package (`c++` and `.net` survive tokenisation, which they
do not under a naive `\\w+` split) and the scores are unit-testable against hand
calculations.

Parameters are the standard k1=1.5, b=0.75. They have not been tuned; the
retrieval evaluation reports lexical-only performance alongside dense-only and
fused, so tuning them would be a measurable exercise rather than a guess.
"""

from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")

#: Extremely common English words plus job-posting boilerplate. Kept short on
#: purpose: aggressive stopword lists remove tokens that are discriminative in
#: this domain ("lead" is a seniority, "go" is a language).
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "you",
        "your",
        "we",
        "our",
        "us",
        "their",
        "they",
        "this",
        "these",
        "those",
        "but",
        "not",
        "all",
        "can",
        "if",
        "into",
        "more",
        "most",
        "other",
        "some",
        "such",
        "than",
        "then",
        "there",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "about",
        "after",
        "before",
        "also",
        "any",
        "been",
        "being",
        "both",
        "each",
        "few",
        "how",
        "may",
        "must",
        "only",
        "own",
        "same",
        "so",
        "too",
        "very",
        "s",
        "t",
        "just",
        "don",
        "now",
    ]
)

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase, keep technology-shaped tokens, drop stopwords.

    `c++`, `.net`, `ci/cd` and `node.js` must survive, so the pattern allows
    `+`, `#`, `.` and `-` inside a token. Leading punctuation is excluded so a
    sentence-ending period does not create a token.
    """
    lowered = text.lower().replace("/", " ")
    return [
        token.strip(".-")
        for token in _TOKEN_RE.findall(lowered)
        if token not in _STOPWORDS and len(token.strip(".-")) > 1
    ]


@dataclass(slots=True)
class BM25Index:
    """An in-memory BM25 index over chunk texts.

    Held in memory rather than in a search engine because the working corpus is
    thousands of postings, not millions: the whole posting list for this dataset
    is a few tens of megabytes, and introducing Elasticsearch to avoid that
    would be infrastructure without a requirement.
    """

    chunk_ids: list[str] = field(default_factory=list)
    #: token -> {document index -> term frequency}
    postings: dict[str, dict[int, int]] = field(default_factory=dict)
    doc_lengths: list[int] = field(default_factory=list)
    average_length: float = 0.0

    # ------------------------------------------------------------------ #
    @classmethod
    def build(cls, documents: dict[str, str]) -> BM25Index:
        """Build from a mapping of chunk_id -> text."""
        index = cls()
        for chunk_id, text in documents.items():
            tokens = tokenize(text)
            doc_index = len(index.chunk_ids)
            index.chunk_ids.append(chunk_id)
            index.doc_lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                index.postings.setdefault(token, {})[doc_index] = count
        total = sum(index.doc_lengths)
        index.average_length = (
            total / len(index.doc_lengths) if index.doc_lengths else 0.0
        )
        return index

    @property
    def size(self) -> int:
        return len(self.chunk_ids)

    # ------------------------------------------------------------------ #
    def search(self, query: str, *, limit: int = 50) -> list[tuple[str, float]]:
        """Return `(chunk_id, score)` best first.

        Uses the standard BM25 with the `log((N - df + 0.5) / (df + 0.5) + 1)`
        IDF variant, whose `+ 1` keeps the value positive for terms appearing in
        more than half the corpus -- the unsmoothed form goes negative there and
        lets a common term *reduce* a document's score.
        """
        if not self.chunk_ids or self.average_length == 0.0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        total_docs = len(self.chunk_ids)
        scores: dict[int, float] = {}

        for token in set(query_tokens):
            posting = self.postings.get(token)
            if not posting:
                continue
            doc_freq = len(posting)
            idf = math.log((total_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
            for doc_index, term_freq in posting.items():
                length_norm = (
                    1 - B + B * (self.doc_lengths[doc_index] / self.average_length)
                )
                contribution = idf * (
                    term_freq * (K1 + 1) / (term_freq + K1 * length_norm)
                )
                scores[doc_index] = scores.get(doc_index, 0.0) + contribution

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(self.chunk_ids[i], score) for i, score in ranked[:limit]]

    # ------------------------------------------------------------------ #
    def save(self, path: Path) -> None:
        """Persist alongside the vector index so both are rebuilt together."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "chunk_ids": self.chunk_ids,
            "postings": self.postings,
            "doc_lengths": self.doc_lengths,
            "average_length": self.average_length,
        }
        path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))

    @classmethod
    def load(cls, path: Path) -> BM25Index | None:
        """Load a previously built index, or None if absent or unreadable.

        Pickle is safe here in a way it usually is not: the only writer is
        `save()` in this same process tree, the file lives inside the index
        directory the operator controls, and it is never accepted from a user or
        over a network. A corrupt or foreign file yields None and the index is
        rebuilt from the corpus.
        """
        if not path.is_file():
            return None
        try:
            payload = pickle.loads(path.read_bytes())  # noqa: S301 - see docstring
        except Exception:
            return None
        if not isinstance(payload, dict) or payload.get("version") != 1:
            return None
        try:
            return cls(
                chunk_ids=list(payload["chunk_ids"]),
                postings=dict(payload["postings"]),
                doc_lengths=list(payload["doc_lengths"]),
                average_length=float(payload["average_length"]),
            )
        except (KeyError, TypeError, ValueError):
            return None


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Fuse ranked id lists into one score map.

    RRF combines rankings by position rather than by score, which is the whole
    point: BM25 scores are unbounded sums of IDF terms and cosine similarities
    live in [-1, 1], so any attempt to add them directly requires a
    normalisation that is itself a tuned, corpus-dependent guess. Position is
    comparable across retrievers by construction.

    `k` damps the contribution of top ranks; 60 is the value from Cormack et
    al. (2009) and has not been tuned here.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")

    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for position, identifier in enumerate(ranking, start=1):
            fused[identifier] = fused.get(identifier, 0.0) + weight / (k + position)
    return fused
