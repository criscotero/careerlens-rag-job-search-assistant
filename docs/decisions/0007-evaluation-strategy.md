# 7. Evaluate retrieval and generation separately; gate on the free one

**Status:** Accepted · **Date:** 2026-08-14

## Context

The original repository had no evaluation. Its README stated plainly that the
project included "no model-quality evaluation" — accurate, and the single
largest gap.

The obvious approach — score end-to-end answers with an LLM judge — has two
problems. It costs money on every run, so it cannot gate CI. And a single
end-to-end score cannot tell you *where* a bad answer came from: retrieval,
generation, or both.

## Decision

Two harnesses, evaluated separately.

**Retrieval evaluation** is deterministic, free, and gates CI. Local
embeddings against a committed golden set of 38 queries with graded relevance
labels. Reports Recall@k, Precision@k, Hit rate@k, nDCG@k, MRR, MAP, distinct
postings per query, and latency percentiles. `--gate` enforces thresholds set
from a measured baseline.

**Answer evaluation** runs each case through the real `AnswerTurn` and applies
deterministic checks first: citation grounding, required and forbidden strings,
whether the system correctly declined. LLM-as-judge is opt-in on top, for the
dimensions no exact check can cover.

The golden sets are deliberately weighted toward the cases that distinguish a
good system from a plausible one: sparse domains, queries with no valid answer,
adversarial injections, contradicted claims, and malformed input.

**Harness health and answer quality fail separately.** A run that did not
execute every case it was asked to, or that produced fewer judgements than it
requested, exits non-zero whether or not a gate was requested: it has not
measured what it claims to measure, and a partial result presented as a whole
one is worse than no result. Deterministic answer failures are quality and fail
only under `--gate`. Without that split the offline run against the fake
provider would either have to gate on a provider that cannot reason, or report
nothing at all when it broke. The policy lives in
`evaluation.runners.answer_run_failures` so it is unit-tested rather than
buried in a script.

## Alternatives considered

**RAGAS or a similar off-the-shelf framework.** Reasonable, and it would have
been faster. Rejected because its metrics are largely LLM-judged, which puts a
paid model on the critical path of the regression gate, and because implementing
the metrics directly means their exact definitions are visible and unit-tested
against hand-computed examples. Recall@k alone has three conventions in common
use.

**Judge everything, gate on judge scores.** Judge scores drift between model
versions, so a gate built on them fails for reasons unrelated to the code.

## Consequences

**Good.** Retrieval quality is gated like any other property of the code, at
zero marginal cost. The harness has already changed four decisions on
measurement rather than intuition: MMR reranking cost 14x latency for no gain
(turned off), `max_chunks_per_job: 3` beat 2 (changed), the system returned ten
results for queries with no valid answer (relevance floor added), and a test
written so it could not pass vacuously exposed a posting lookup that resolved 0
of 25 real postings (rewritten as a key lookup).

**Bad — stated honestly.** Golden labels are generated from hand-written
title-and-metadata rules and then reviewed. Because the rules key on titles,
the set rewards a retriever that matches titles well, which flatters the lexical
arm and understates the dense arm's ability to find a posting whose title is
unhelpful. The absolute numbers are a regression baseline, not a measure of
real-world quality.

**Bad.** 38 retrieval queries and 12 answer cases is still small. A single
case flipping moves a macro-averaged metric by ~3% — better than the ~5% of the
original 23-query set, but the gate thresholds still carry headroom for exactly
that reason.

**Bad.** The free half of this split is retrieval, so **answer quality against a
real provider is entirely unmeasured** and nothing in CI will ever measure it.
The offline run exercises the plumbing: it reaches 75.0% (9/12) against the fake
provider, from 3 distinct retrieval results across 12 cases, and three cases
fail on judgements a provider that cannot reason structurally cannot make. That
is a statement about the harness and the guardrails, not about answer quality,
and it should not be read as one.
