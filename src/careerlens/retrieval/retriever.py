"""Hybrid retrieval over job postings.

The pipeline, and why each stage exists:

    query + profile
          |
    [1] query construction      focused text, not a resume paragraph
          |
    [2] metadata pre-filter     explicit constraints become eligibility
          |
    [3a] dense search           semantic match, wide candidate pool
    [3b] BM25 search            exact-token match, wide candidate pool
          |
    [4] reciprocal rank fusion  combine by position, not by incomparable score
          |
    [5] posting consolidation   chunks -> postings; a job appears once
          |
    [6] rerank (MMR)            relevance vs diversity across postings
          |
    top-k postings + provenance

Stage 5 is the one that changed results most. The previous implementation
retrieved four *chunks* and handed them to the model. Since a long posting is
split into many chunks and its chunks are all similar to the same query, a
single verbose listing routinely occupied every slot -- the user asked for job
options and got one job, four times. Consolidating to postings and capping
chunks per posting fixed that directly, and it is what `distinct_jobs` in the
retrieval evaluation measures.

Stage 2 is a *pre*-filter, applied inside the vector query rather than by
discarding results afterwards. Post-filtering silently shrinks top-k: ask for 6
remote roles, retrieve 6 chunks, drop the 4 that are on-site, show 2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from careerlens.config import RetrievalSettings
from careerlens.domain.models import (
    EmploymentType,
    JobPosting,
    RetrievedChunk,
    RetrievedJob,
    Seniority,
    WorkMode,
)
from careerlens.exceptions import RetrievalError
from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.llm.schemas.search import SearchIntent
from careerlens.observability import get_logger, record_retrieval, span
from careerlens.retrieval.indexing import RetrievalIndex
from careerlens.retrieval.lexical import reciprocal_rank_fusion
from careerlens.retrieval.reranker import mmr_rerank

log = get_logger(__name__)


@dataclass(slots=True)
class RetrievalRequest:
    """Everything retrieval needs. A value object so it can be logged and replayed."""

    query: str
    profile: ResumeProfile | None = None
    intent: SearchIntent | None = None
    top_k: int | None = None
    #: Skip metadata filtering. Used by the retrieval evaluation, which measures
    #: ranking quality and must not have candidates removed by filters.
    disable_filters: bool = False


@dataclass(slots=True)
class RetrievalResult:
    """Ranked postings plus enough provenance to explain and evaluate the run."""

    jobs: list[RetrievedJob] = field(default_factory=list)
    query_text: str = ""
    applied_filter: dict[str, Any] | None = None
    dense_candidates: int = 0
    lexical_candidates: int = 0
    fused_candidates: int = 0
    latency_ms: float = 0.0
    degraded: bool = False
    #: Set when filters were relaxed because they matched nothing.
    filters_relaxed: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.jobs

    @property
    def job_ids(self) -> set[str]:
        return {job.job_id for job in self.jobs}

    def telemetry(self) -> dict[str, Any]:
        return {
            "retrieved_jobs": len(self.jobs),
            "retrieved_job_ids": [j.job_id for j in self.jobs][:10],
            "dense_candidates": self.dense_candidates,
            "lexical_candidates": self.lexical_candidates,
            "fused_candidates": self.fused_candidates,
            "retrieval_ms": round(self.latency_ms, 2),
            "filters_relaxed": self.filters_relaxed,
            "degraded": self.degraded,
        }


class HybridRetriever:
    """Dense + lexical retrieval with posting-level consolidation."""

    def __init__(self, index: RetrievalIndex, settings: RetrievalSettings) -> None:
        self._index = index
        self._settings = settings

    @property
    def index(self) -> RetrievalIndex:
        """The underlying index, for callers that need a key lookup rather
        than a search (see `fetch_posting`)."""
        return self._index

    # ------------------------------------------------------------------ #
    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        started = time.perf_counter()
        config = self._settings
        top_k = request.top_k or config.top_k_jobs

        query_text = build_query(request)
        if not query_text.strip():
            return RetrievalResult(query_text="", latency_ms=0.0)

        where = None if request.disable_filters else build_filter(request.intent)

        with span("retrieval.search", top_k=top_k, filtered=bool(where)):
            dense, lexical = self._search(query_text, where)

            # A filter that matches nothing yields an empty result the user
            # reads as "there are no such jobs". Retrying unfiltered and saying
            # so is more useful than a blank answer, and the caller is told the
            # constraint was relaxed so the generated answer can mention it.
            relaxed = False
            if where and not dense and not lexical:
                log.info("retrieval.filter_relaxed", filter=where)
                dense, lexical = self._search(query_text, None)
                relaxed = True
                where = None

            fused = self._fuse(dense, lexical)
            jobs = self._consolidate(fused, dense, lexical)
            jobs = self._rerank(jobs, query_text, top_k)

        latency = (time.perf_counter() - started) * 1000.0
        record_retrieval(
            stage="hybrid", latency_s=latency / 1000.0, result_count=len(jobs)
        )

        result = RetrievalResult(
            jobs=jobs,
            query_text=query_text,
            applied_filter=where,
            dense_candidates=len(dense),
            lexical_candidates=len(lexical),
            fused_candidates=len(fused),
            latency_ms=latency,
            filters_relaxed=relaxed,
        )
        log.info("retrieval.completed", **result.telemetry())
        return result

    # ------------------------------------------------------------------ #
    def _search(
        self, query_text: str, where: dict[str, Any] | None
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        dense = self._dense_search(query_text, where)
        lexical = self._lexical_search(query_text, where) if self._use_lexical() else []
        return dense, lexical

    def _use_lexical(self) -> bool:
        return self._settings.hybrid_enabled and self._index.hybrid_available

    def _dense_search(
        self, query_text: str, where: dict[str, Any] | None
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        try:
            embedding = self._index.embedder.embed_query(query_text)
            matches = self._index.store.query(
                embedding=embedding,
                limit=self._settings.dense_candidates,
                where=where,
            )
        except Exception as exc:
            raise RetrievalError("Dense retrieval failed") from exc

        record_retrieval(stage="dense", latency_s=time.perf_counter() - started)
        return [
            RetrievedChunk(
                chunk_id=match.chunk_id,
                job_id=str(match.metadata.get("job_id", "")),
                text=match.text,
                metadata=match.metadata,
                dense_rank=rank,
                dense_score=match.score,
            )
            for rank, match in enumerate(matches, start=1)
            if match.metadata.get("job_id")
        ]

    def _lexical_search(
        self, query_text: str, where: dict[str, Any] | None
    ) -> list[RetrievedChunk]:
        """BM25 over chunk text.

        BM25 has no metadata index, so when a filter is active we over-fetch and
        apply it in Python against the vector store's metadata. Over-fetching by
        4x keeps the post-filtered pool close to the requested candidate count
        without needing a second index.
        """
        assert self._index.lexical is not None
        started = time.perf_counter()

        limit = self._settings.lexical_candidates * (4 if where else 1)
        hits = self._index.lexical.search(query_text, limit=limit)
        if not hits:
            return []

        # BM25 returns ids only. Fetch the real text and metadata by id so that
        # lexical-only hits carry the same payload as dense ones -- without this
        # they cannot be turned into postings and the lexical arm contributes
        # nothing to the final result.
        stored = self._index.store.get_many([chunk_id for chunk_id, _ in hits])

        chunks: list[RetrievedChunk] = []
        for chunk_id, score in hits:
            entry = stored.get(chunk_id)
            if entry is None or not entry.metadata.get("job_id"):
                continue
            if where and not _matches_where(entry.metadata, where):
                continue
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    job_id=str(entry.metadata["job_id"]),
                    text=entry.text,
                    metadata=entry.metadata,
                    lexical_rank=len(chunks) + 1,
                    lexical_score=score,
                )
            )
            if len(chunks) >= self._settings.lexical_candidates:
                break

        record_retrieval(stage="lexical", latency_s=time.perf_counter() - started)
        return chunks

    # ------------------------------------------------------------------ #
    def _fuse(
        self, dense: list[RetrievedChunk], lexical: list[RetrievedChunk]
    ) -> dict[str, float]:
        if not lexical:
            return {
                c.chunk_id: 1.0 / (self._settings.rrf_k + (c.dense_rank or 1))
                for c in dense
            }
        if not dense:
            return {
                c.chunk_id: 1.0 / (self._settings.rrf_k + (c.lexical_rank or 1))
                for c in lexical
            }
        return reciprocal_rank_fusion(
            [[c.chunk_id for c in dense], [c.chunk_id for c in lexical]],
            k=self._settings.rrf_k,
        )

    def _consolidate(
        self,
        fused: dict[str, float],
        dense: list[RetrievedChunk],
        lexical: list[RetrievedChunk],
    ) -> list[RetrievedJob]:
        """Group chunks into postings.

        A posting's score is its best chunk's fused score plus a small bonus for
        each additional matching chunk. The bonus is deliberately small and
        saturating: a posting matching in three places is better evidence than
        one matching in a single sentence, but a long posting must not win purely
        for having more chunks to match with.
        """
        by_chunk: dict[str, RetrievedChunk] = {}
        for chunk in (*lexical, *dense):
            # Dense last so its text (which is populated) wins on collision.
            existing = by_chunk.get(chunk.chunk_id)
            if existing is None:
                by_chunk[chunk.chunk_id] = chunk
            else:
                by_chunk[chunk.chunk_id] = existing.model_copy(
                    update={
                        "dense_rank": existing.dense_rank or chunk.dense_rank,
                        "dense_score": existing.dense_score or chunk.dense_score,
                        "lexical_rank": existing.lexical_rank or chunk.lexical_rank,
                        "lexical_score": existing.lexical_score or chunk.lexical_score,
                        "text": existing.text or chunk.text,
                        "metadata": {**chunk.metadata, **existing.metadata},
                    }
                )

        grouped: dict[str, list[RetrievedChunk]] = {}
        for chunk_id, chunk in by_chunk.items():
            scored = chunk.model_copy(update={"score": fused.get(chunk_id, 0.0)})
            grouped.setdefault(chunk.job_id, []).append(scored)

        jobs: list[RetrievedJob] = []
        for job_id, chunks in grouped.items():
            ordered = sorted(chunks, key=lambda c: -c.score)
            kept = tuple(ordered[: self._settings.max_chunks_per_job])
            best = kept[0].score
            extra = sum(c.score for c in kept[1:])
            score = best + 0.25 * extra

            posting = _posting_from_metadata(job_id, kept[0].metadata)
            if posting is None:
                continue
            jobs.append(RetrievedJob(posting=posting, chunks=kept, score=score))

        return sorted(jobs, key=lambda j: (-j.score, j.job_id))

    def _rerank(
        self, jobs: list[RetrievedJob], query_text: str, top_k: int
    ) -> list[RetrievedJob]:
        above_floor = self._apply_relevance_floor(jobs)
        if not above_floor:
            return []

        if self._settings.rerank_enabled and len(above_floor) > top_k:
            # Only the head of the fused ranking enters MMR: reranking embeds
            # each candidate, and a posting ranked 40th by fusion does not
            # become a top-6 result by being diverse.
            pool = above_floor[: self._settings.rerank_candidates]
            with span("retrieval.rerank", candidates=len(pool)):
                selected = mmr_rerank(
                    pool,
                    query_text=query_text,
                    embedder=self._index.embedder,
                    top_k=top_k,
                    lambda_=self._settings.mmr_lambda,
                )
        else:
            selected = above_floor[:top_k]

        return [job.with_rank(rank) for rank, job in enumerate(selected, start=1)]

    def _apply_relevance_floor(self, jobs: list[RetrievedJob]) -> list[RetrievedJob]:
        """Drop postings the corpus does not actually have a match for.

        Without this, retrieval always returns `top_k` results, because a
        nearest-neighbour search always has a nearest neighbour. Ask this system
        about underwater welding and it will confidently hand you six software
        jobs -- which is not a ranking problem, it is the system being unable to
        say "no".

        Thresholding on dense cosine similarity rather than on the fused score:
        RRF scores are derived from ranks and mean nothing in absolute terms,
        while cosine similarity is comparable across queries.

        Two levels. If the best chunk in the corpus does not clear
        `min_query_similarity`, nothing is returned at all. Otherwise individual
        postings below `min_job_similarity` are dropped, which trims the tail
        without discarding a query that does have real matches.
        """
        config = self._settings
        scored = [j for j in jobs if j.score >= config.min_relevance_score]
        if not scored:
            return []

        def best_dense(job: RetrievedJob) -> float:
            return max(
                (c.dense_score for c in job.chunks if c.dense_score is not None),
                default=0.0,
            )

        corpus_best = max((best_dense(job) for job in scored), default=0.0)
        if corpus_best < config.min_query_similarity:
            log.info(
                "retrieval.below_relevance_floor",
                best_similarity=round(corpus_best, 4),
                floor=config.min_query_similarity,
                candidates=len(scored),
            )
            return []

        kept = [job for job in scored if best_dense(job) >= config.min_job_similarity]
        # A lexical-only hit has no dense score and would be dropped by the
        # filter above. Keep the top few: an exact-token match the dense arm
        # missed is precisely what the lexical arm exists to catch.
        if not kept:
            kept = scored[: config.top_k_jobs]
        return kept


# --------------------------------------------------------------------------- #
# Query construction
# --------------------------------------------------------------------------- #
def build_query(request: RetrievalRequest) -> str:
    """Compose the text that is embedded and BM25-searched.

    Order matters. The embedding model truncates at 256 word pieces, so the
    user's actual request goes first and profile context follows. The profile
    contributes *terms* (titles, skills), never the prose headline -- concatenating
    a recruiter-style paragraph onto every query is what made the previous
    implementation's retrieval so diffuse.
    """
    parts: list[str] = []

    if request.intent and request.intent.search_query:
        parts.append(request.intent.search_query)
    elif request.query:
        parts.append(request.query)

    if request.intent and request.intent.keywords:
        parts.append(" ".join(request.intent.keywords))

    if request.profile is not None and not request.profile.is_empty():
        profile_terms = request.profile.retrieval_text()
        if profile_terms:
            parts.append(profile_terms)

    seen: set[str] = set()
    tokens: list[str] = []
    for token in " ".join(parts).split():
        key = token.lower()
        if key not in seen:
            seen.add(key)
            tokens.append(token)
    return " ".join(tokens)


def build_filter(intent: SearchIntent | None) -> dict[str, Any] | None:
    """Turn explicitly-stated constraints into a metadata filter.

    Only constraints the user stated become filters -- see the query_understanding
    prompt. Unknown values are always admitted: the corpus has no work-mode
    column and seniority labels are missing on a meaningful share of postings, so
    excluding "unknown" would discard good matches for a data-quality reason the
    user has no visibility into.
    """
    if intent is None:
        return None

    clauses: list[dict[str, Any]] = []

    if intent.seniority is not None and intent.seniority is not Seniority.UNKNOWN:
        clauses.append(
            {"seniority": {"$in": [str(intent.seniority), str(Seniority.UNKNOWN)]}}
        )
    if (
        intent.employment_type is not None
        and intent.employment_type is not EmploymentType.UNKNOWN
    ):
        clauses.append(
            {
                "employment_type": {
                    "$in": [str(intent.employment_type), str(EmploymentType.UNKNOWN)]
                }
            }
        )
    if intent.work_mode is WorkMode.REMOTE:
        # Remote is the one work-mode filter worth applying: it is reliably
        # detectable from the location field and it is a hard constraint for the
        # people who ask for it. "Hybrid" and "onsite" are too weakly signalled
        # in this corpus to filter on without discarding valid matches.
        clauses.append({"work_mode": {"$eq": str(WorkMode.REMOTE)}})

    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
#: Ordinals probed when fetching a posting by id. Chunk ids are
#: `{job_id}::{ordinal}` by construction, so a posting can be reassembled with
#: one batched key lookup. The corpus averages 4.3 chunks per posting; 24 is a
#: generous ceiling that still costs one round trip.
_MAX_LOOKUP_ORDINALS = 24


def fetch_posting(index: RetrievalIndex, job_id: str) -> JobPosting | None:
    """Fetch one posting by its id, reassembled from its chunks.

    A key lookup, not a search. The previous implementation ran a similarity
    search for the job_id string and scanned the top 25 results for a match --
    which never worked, because job ids live in chunk *metadata* and never
    appear in chunk *text*. It passed its test only because the test fixture
    held fewer postings than the search returned, so every posting came back
    regardless of relevance.

    Returns the posting with its full description reassembled in chunk order,
    which is also better input for cover-letter drafting than the retrieved
    excerpt the caller would otherwise have.
    """
    stored = index.store.get_many(
        [f"{job_id}::{ordinal}" for ordinal in range(_MAX_LOOKUP_ORDINALS)]
    )
    if not stored:
        return None

    def ordinal_of(chunk_id: str) -> int:
        try:
            return int(chunk_id.rsplit("::", 1)[1])
        except (IndexError, ValueError):  # pragma: no cover - ids are generated
            return 0

    ordered = sorted(stored.values(), key=lambda c: ordinal_of(c.chunk_id))
    posting = _posting_from_metadata(job_id, ordered[0].metadata)
    if posting is None:
        return None

    return posting.model_copy(
        update={"description": "\n\n".join(chunk.text for chunk in ordered)}
    )


def _posting_from_metadata(job_id: str, metadata: dict[str, Any]) -> JobPosting | None:
    """Rebuild a posting from stored chunk metadata.

    Returns None when metadata is too thin to construct one -- which happens for
    BM25-only hits whose metadata was reconstructed from the chunk id. Those
    postings still surface via the dense side; dropping them here is preferable
    to showing a card with an empty title.
    """
    title = str(metadata.get("title") or "").strip()
    company = str(metadata.get("company") or "").strip()
    if not title or not company:
        return None

    def _enum(raw: Any, enum_cls: Any, default: Any) -> Any:
        try:
            return enum_cls(str(raw))
        except ValueError:
            return default

    return JobPosting(
        job_id=job_id,
        title=title,
        company=company,
        location=str(metadata.get("location") or ""),
        description="",
        url=str(metadata.get("url") or ""),
        seniority=_enum(metadata.get("seniority"), Seniority, Seniority.UNKNOWN),
        employment_type=_enum(
            metadata.get("employment_type"), EmploymentType, EmploymentType.UNKNOWN
        ),
        work_mode=_enum(metadata.get("work_mode"), WorkMode, WorkMode.UNKNOWN),
        industry=str(metadata.get("industry") or ""),
        job_function=str(metadata.get("job_function") or ""),
        posted_date=str(metadata.get("posted_date") or ""),
    )


def _matches_where(metadata: dict[str, Any], where: dict[str, Any]) -> bool:
    """Evaluate a filter in Python, for the BM25 path."""
    from careerlens.infrastructure.vector_store.memory_store import _matches_filter

    return _matches_filter(metadata, where)
