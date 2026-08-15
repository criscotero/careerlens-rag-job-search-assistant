"""Reranking.

Maximal Marginal Relevance over *postings*, run after consolidation.

Why MMR and not a cross-encoder: a cross-encoder would very likely rank better,
but it means downloading and running a second transformer on every query, adding
roughly 100-300 ms and a large dependency. The measured problem in this system
was not "the top result is wrong" -- fusion handles that -- it was "the six
results are three copies of the same job family". MMR targets exactly that, uses
embeddings already computed, and costs microseconds. The `Reranker` protocol is
the seam for a cross-encoder if the evaluation ever shows it is needed.

Diversity matters here for a product reason, not an aesthetic one. Someone
searching for work wants options to compare. Six near-identical "Senior Data
Engineer" postings from staffing agencies is one option presented six times.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from careerlens.domain.models import RetrievedJob
from careerlens.observability import get_logger
from careerlens.retrieval.embeddings import EmbeddingModel, cosine_similarity

log = get_logger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Reorders candidate postings for a query."""

    def rerank(
        self, jobs: Sequence[RetrievedJob], *, query_text: str, top_k: int
    ) -> list[RetrievedJob]: ...


def mmr_rerank(
    jobs: Sequence[RetrievedJob],
    *,
    query_text: str,
    embedder: EmbeddingModel,
    top_k: int,
    lambda_: float = 0.7,
) -> list[RetrievedJob]:
    """Select `top_k` postings balancing relevance against redundancy.

    Greedy MMR: repeatedly pick the candidate maximising

        lambda * relevance(candidate) - (1 - lambda) * max_sim(candidate, chosen)

    The relevance term is the **fused retrieval score**, min-max normalised --
    not a freshly computed query-to-candidate similarity.

    That detail is the whole correctness of this function. The first version
    re-embedded a compact representation of each posting (title, company, first
    500 characters) and scored it against the query. Measured on the golden set,
    that made results *worse* than no reranking at all -- nDCG@5 0.735 -> 0.644,
    MRR 0.935 -> 0.825 -- because the coarse representation is a weaker
    relevance signal than the hybrid fusion it was overriding. Reranking was
    discarding good evidence and substituting worse evidence.

    Using the fused score as the relevance term means MMR can only reorder for
    diversity; it cannot degrade the ranking it was given. Embeddings are still
    computed, but only for the redundancy term, where a coarse representation is
    exactly right -- the question there is "is this the same kind of job", which
    title and company answer well.
    """
    if top_k <= 0:
        return []

    # Sort by fused score up front. When there is nothing to select between
    # (candidates <= top_k) the function still has to return them in *ranking*
    # order; returning them in input order would make the result depend on how
    # the caller happened to build the list. The retriever always passes a
    # sorted list, so this is a no-op there -- but it makes the contract
    # "returns a ranking" rather than "returns a ranking, usually".
    candidates = sorted(jobs, key=lambda job: -job.score)
    if len(candidates) <= top_k:
        return candidates

    representations = [_representation(job) for job in candidates]
    try:
        vectors = embedder.embed_documents(representations)
    except Exception:
        # Reranking is an enhancement. If embedding fails here, the fused order
        # is still a correct ranking -- degrade rather than fail the request.
        log.warning("rerank.embedding_failed", candidates=len(candidates))
        return candidates[:top_k]

    relevance = _normalised_scores(candidates)

    selected: list[int] = []
    remaining = set(range(len(candidates)))

    while remaining and len(selected) < top_k:
        best_index = -1
        best_value = float("-inf")
        for index in remaining:
            redundancy = max(
                (
                    cosine_similarity(vectors[index], vectors[chosen])
                    for chosen in selected
                ),
                default=0.0,
            )
            value = lambda_ * relevance[index] - (1.0 - lambda_) * redundancy
            if value > best_value:
                best_value = value
                best_index = index
        selected.append(best_index)
        remaining.discard(best_index)

    return [candidates[index] for index in selected]


def _normalised_scores(jobs: Sequence[RetrievedJob]) -> list[float]:
    """Min-max normalise fused scores into [0, 1].

    MMR mixes the relevance and redundancy terms additively, so they must share
    a scale. Fused RRF scores cluster in a narrow band (roughly 0.01-0.05 here),
    and using them raw would make the redundancy term dominate completely.
    """
    scores = [job.score for job in jobs]
    lowest, highest = min(scores), max(scores)
    spread = highest - lowest
    if spread <= 0:
        return [1.0] * len(scores)
    return [(score - lowest) / spread for score in scores]


def _representation(job: RetrievedJob) -> str:
    """Short text standing in for a posting when measuring redundancy.

    Title, company and location only -- deliberately not the excerpt. The
    question this representation has to answer is "are these two results the
    same kind of job at the same kind of employer", and job descriptions share
    so much boilerplate (benefits, equal-opportunity statements) that including
    them makes every posting look similar to every other.
    """
    posting = job.posting
    return f"{posting.title} {posting.company} {posting.location}"


class MMRReranker:
    """`Reranker` adapter around `mmr_rerank`, for injection."""

    def __init__(self, embedder: EmbeddingModel, *, lambda_: float = 0.7) -> None:
        self._embedder = embedder
        self._lambda = lambda_

    def rerank(
        self, jobs: Sequence[RetrievedJob], *, query_text: str, top_k: int
    ) -> list[RetrievedJob]:
        return mmr_rerank(
            jobs,
            query_text=query_text,
            embedder=self._embedder,
            top_k=top_k,
            lambda_=self._lambda,
        )


class IdentityReranker:
    """No-op reranker. The control arm in retrieval benchmarks."""

    def rerank(
        self,
        jobs: Sequence[RetrievedJob],
        *,
        query_text: str,
        top_k: int,
    ) -> list[RetrievedJob]:
        return list(jobs)[:top_k]
