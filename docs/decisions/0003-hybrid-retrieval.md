# 3. Hybrid retrieval with posting-level consolidation

**Status:** Accepted · **Date:** 2026-08-14

## Context

The original retriever called `similarity_search(query, k=4)` over 500-character
chunks. Three problems, in increasing severity:

1. **Chunk size.** 500 characters splits mid-requirement. The generator
   routinely saw "5+ years of experience with" and nothing else.
2. **Dense-only matching.** Job search is full of exact tokens that carry
   enormous signal and that a 384-dimensional embedding blurs: "PostgreSQL" and
   "MySQL" sit close in embedding space and are completely different
   requirements.
3. **Chunk-level top-k.** A long posting produces many chunks, all similar to
   the same query. A single verbose listing routinely occupied all four slots.
   The user asked for job options and got one job, four times.

## Decision

```
query + profile
      ↓
[1] focused query      titles and skills, never the prose headline
      ↓
[2] metadata pre-filter    explicit constraints become eligibility
      ↓
[3a] dense (60 candidates)   [3b] BM25 (60 candidates)
      ↓
[4] reciprocal rank fusion (k=60)
      ↓
[5] consolidate chunks → postings, best 3 chunks each
      ↓
[6] relevance floor      lets retrieval return nothing
      ↓
top 6 postings
```

Chunk size raised to 1200 characters (~one section of a posting) with 150
characters of overlap.

## Alternatives considered

**Dense only, with a better embedding model.** Measured: dense-only reaches
nDCG@5 0.623 / MRR 0.833 against hybrid's 0.717 / 0.902 on the same index. The
gap is largest exactly where expected — queries with a literal technology token.

**Score normalisation instead of RRF.** BM25 scores are unbounded sums of IDF
terms; cosine similarities live in [-1, 1]. Combining them directly requires a
normalisation that is itself a tuned, corpus-dependent guess. RRF combines by
*position*, which is comparable across retrievers by construction.

**Post-filtering instead of pre-filtering.** Post-filtering silently shrinks
top-k: ask for 6 remote roles, retrieve 6 chunks, drop the 4 that are on-site,
show 2.

## Consequences

Measured on the 38-case golden set (34 scored; 4 are expect-empty):

| Variant | P@1 | P@5 | nDCG@5 | MRR | p95 |
|---|---|---|---|---|---|
| dense only | 0.765 | 0.547 | 0.623 | 0.833 | 114 ms |
| lexical only (BM25) | 0.735 | 0.147 | 0.285 | 0.735 | 50 ms |
| **hybrid (RRF)** | **0.853** | **0.647** | **0.717** | **0.902** | **57 ms** |

Consolidation raised distinct postings per query from a chunk-level equivalent
to a stable 9.7 out of 10 — the diversity problem is gone.

**Bad.** Two indexes to build and keep in sync. `open_index` detects drift
between them and degrades to dense-only with a warning rather than returning
ids that no longer exist.

**Bad.** BM25 is held in memory and rebuilt with the vector index. Fine for
thousands of postings; it is the first thing that would need to change at a
million.
