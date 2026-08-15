# 5. Embedded Chroma, no separate datastore

**Status:** Accepted · **Date:** 2026-08-14

## Context

The system needs to store ~1,700 chunk vectors (up to ~30,000 for the full
corpus), query them by nearest neighbour with a metadata filter, and rebuild
them from a CSV. It runs as a single process. There is no multi-tenancy, no
write concurrency, and nothing persisted beyond the derived index.

## Decision

Chroma, embedded, persisting to a directory. No vector-database server, no
Postgres, no Redis.

Behind `infrastructure/vector_store/base.VectorStore`, so the choice is
replaceable and so tests can run against `InMemoryVectorStore`.

## Alternatives considered

**pgvector.** The right answer if postings needed relational queries or if
several processes wrote concurrently. Neither is true. It would add a container,
a migration story, and a connection pool to a system that persists one derived
artefact.

**A managed vector database (Pinecone, Weaviate, Qdrant Cloud).** Adds a network
hop on the request path, a credential, a bill, and a dependency that makes the
evaluation suite non-reproducible offline. For a corpus this size, embedded
brute-force-adjacent HNSW is not the bottleneck — query latency is dominated by
*embedding* the query, not by searching the index.

**FAISS + a separate metadata store.** Faster search, but metadata filtering
becomes our problem, and metadata pre-filtering is load-bearing here (ADR 0003).

## Consequences

**Good.** `docker compose up` produces a working system with two services and no
external dependencies. A clean checkout builds an index in under a minute.

**Bad.** Does not scale horizontally. Two API replicas would each need their own
index directory, or a shared volume with only one writer. This is written down
rather than solved because the workload does not require solving it — see
docs/architecture.md, "What would change at scale".

**Bad.** BM25 is a separate in-memory index rather than part of the store, so
the two can drift. `open_index` detects that and degrades to dense-only.

**Note.** `ConversationStore` is in-process for the same reason and with the
same limitation. It is explicitly not durable, which is deliberate: it holds
resume-derived personal data, and durable storage would need a retention policy
and a deletion path that are not built.
