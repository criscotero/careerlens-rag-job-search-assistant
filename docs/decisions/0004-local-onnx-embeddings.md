# 4. Local ONNX embeddings, not a hosted embedding API and not torch

**Status:** Accepted · **Date:** 2026-08-14

## Context

Two independent choices, made together.

**Which model.** The original used `paraphrase-MiniLM-L6-v2`. The
`paraphrase-*` checkpoints are trained for *symmetric* similarity — "are these
two sentences saying the same thing?" A short query against a 4000-character job
posting is an *asymmetric* task.

**Which runtime.** sentence-transformers pulls torch: ~2.5 GB installed, several
minutes of CI install time, and a container image an order of magnitude larger
than the application needs.

## Decision

Use `all-MiniLM-L6-v2`, run through **onnxruntime** via the runtime bundled with
chromadb. Keep a `sentence-transformers` backend behind an optional extra for
anyone who needs a checkpoint without an ONNX export.

Embeddings are computed **locally**, never through a paid API.

## Alternatives considered

**A hosted embedding API (`text-embedding-3-small`).** Almost certainly better
retrieval quality. Rejected for this project because it makes every index
rebuild cost money and makes the retrieval evaluation — the thing that gates CI
— depend on a network and a credential. A free, offline, reproducible evaluation
was worth more here than the quality delta. This is the most defensible thing to
revisit first; see "Future improvements" in the README.

**A larger local model (bge-base, gte-base).** Better quality, ~3x the
embedding time, and back to needing torch. Not obviously worth it before the
retrieval evaluation says the current model is the bottleneck.

## Consequences

**Good.** Virtualenv 1.9 GB → 453 MB. CI installs in well under a minute.
Rebuilding the whole index costs nothing and takes ~55 s for 1,707 chunks on a
laptop. The retrieval evaluation runs offline and gates every merge.

**Good.** The index carries a fingerprint covering the embedding model,
dimension, distance metric and chunking parameters. `open_index` refuses to
serve a query against a mismatched fingerprint — without which, changing the
embedding model produces a system that answers every question confidently using
neighbours computed in a different vector space. No error, no warning, just
silently meaningless results. That is the most dangerous failure mode a RAG
system has, because it looks like it works.

**Bad.** The ONNX backend ships exactly one model. Anything else requires the
`sentence-transformers` extra, and `build_embedder` fails loudly rather than
silently substituting.

**Bad.** Embedding runs on the request path at ~35 texts/second on CPU, which is
why query latency is tens of milliseconds rather than single digits.
