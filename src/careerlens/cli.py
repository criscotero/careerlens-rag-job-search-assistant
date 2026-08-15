"""Command-line entry point.

    careerlens serve          run the API
    careerlens index          build the retrieval index
    careerlens search "..."   query the index (no model call)
    careerlens ask "..."      one full turn, printed with its cost
    careerlens config         show the effective configuration
    careerlens doctor         diagnose a broken setup

`doctor` exists because the two questions asked when this project does not work
are "is the index built?" and "is a key configured?", and answering them should
not require reading source.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from careerlens import __version__
from careerlens.config import get_settings
from careerlens.exceptions import CareerLensError
from careerlens.observability import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="careerlens", description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"careerlens {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Run the API server.")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")

    index = subparsers.add_parser("index", help="Build the retrieval index.")
    index.add_argument("--reset", action="store_true")
    index.add_argument("--limit", type=int, default=None)
    index.add_argument("--corpus", type=Path, default=None)
    index.add_argument("--quiet", action="store_true")
    index.add_argument(
        "--skip-if-current",
        action="store_true",
        help="Exit successfully if the existing index already matches the config.",
    )

    search = subparsers.add_parser("search", help="Query the index (no model call).")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=6)

    ask = subparsers.add_parser("ask", help="One full turn.")
    ask.add_argument("message")

    subparsers.add_parser("config", help="Show the effective configuration.")
    subparsers.add_parser("doctor", help="Diagnose the setup.")

    args = parser.parse_args(argv)
    configure_logging(level="WARNING", fmt="console", force=True)

    handlers = {
        "serve": _serve,
        "index": _index,
        "search": _search,
        "ask": _ask,
        "config": _config,
        "doctor": _doctor,
    }
    try:
        return handlers[args.command](args)
    except CareerLensError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _serve(args: Any) -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "careerlens.api.app:app",
        host=args.host or settings.api.host,
        port=args.port or settings.api.port,
        reload=args.reload,
        # Our own JSON formatter owns log shaping; uvicorn's would double it.
        log_config=None,
        timeout_graceful_shutdown=int(settings.api.graceful_shutdown_s),
    )
    return 0


def _index(args: Any) -> int:
    """Build the retrieval index.

    Public despite the underscore: `scripts/build_index.py` calls it. Named
    with an underscore because it is a CLI handler, not part of the library API.

    Implemented here rather than by importing `scripts/`. The installed
    `careerlens` entry point runs from any working directory, and `scripts/` is
    not a package -- importing it only ever worked because running from the
    repository root put the CWD on `sys.path`. From anywhere else the command
    died with `ModuleNotFoundError: No module named 'scripts'`.

    `scripts/build_index.py` now delegates here, so the two cannot diverge.
    """
    from careerlens.retrieval.indexing import build_index
    from careerlens.retrieval.ingestion import load_postings

    settings = get_settings()
    corpus = getattr(args, "corpus", None) or settings.corpus_path

    # Skip when the index is already current. `docker compose up` re-runs the
    # indexer on every start, and rebuilding an unchanged corpus took ten
    # minutes before the API would come up. The fingerprint already encodes
    # everything that would invalidate the index, so "current" is checkable.
    if getattr(args, "skip_if_current", False) and not args.reset:
        current, reason = _index_is_current(settings)
        if current:
            print(f"Index is already current ({reason}); skipping rebuild.")
            return 0
        print(f"Rebuilding: {reason}")

    postings, report = load_postings(
        corpus, chunking=settings.chunking, limit=args.limit
    )
    print(
        f"Ingested {report.accepted:,} of {report.total_rows:,} rows "
        f"({report.rejection_rate:.1%} rejected)"
    )
    for reason, count in report.rejected.most_common():
        print(f"  - {reason:<24} {count:>6,}")

    if not postings:
        print("error: no usable postings", file=sys.stderr)
        return 1

    result = build_index(
        postings,
        settings=settings,
        reset=args.reset,
        progress=not getattr(args, "quiet", False),
    )
    print(
        f"\nIndexed {result.chunks:,} chunks from {result.postings:,} postings "
        f"({result.chunks_per_posting:.1f} chunks/posting) "
        f"in {result.duration_s:.1f}s"
    )
    print(f"Fingerprint: {result.fingerprint}")
    return 0


def _index_is_current(settings: Any) -> tuple[bool, str]:
    """Whether the on-disk index can be reused as-is.

    Reusable only when it exists, is non-empty, carries a fingerprint, and that
    fingerprint matches the running configuration. A missing fingerprint counts
    as not current: it predates fingerprinting, so compatibility is unknown and
    rebuilding is the safe answer.
    """
    from careerlens.infrastructure.vector_store import ChromaVectorStore

    if not settings.index_dir.is_dir():
        return False, "no index directory"
    try:
        store = ChromaVectorStore(
            directory=settings.index_dir,
            collection=settings.retrieval.collection,
            distance=settings.retrieval.distance,
        )
        count = store.count()
        stored = store.get_fingerprint()
    except CareerLensError:
        return False, "index unreadable"

    if count == 0:
        return False, "index is empty"
    if stored is None:
        return False, "index has no fingerprint"
    if stored != settings.index_fingerprint:
        return False, "configuration changed since the index was built"
    return True, f"{count:,} chunks, fingerprint matches"


def _search(args: Any) -> int:
    from careerlens.retrieval.indexing import open_index
    from careerlens.retrieval.retriever import HybridRetriever, RetrievalRequest

    settings = get_settings()
    retriever = HybridRetriever(open_index(settings), settings.retrieval)
    result = retriever.retrieve(RetrievalRequest(query=args.query, top_k=args.top_k))

    if result.is_empty:
        print("No postings matched. Nothing in the index is relevant to that query.")
        return 0

    print(f"{len(result.jobs)} postings in {result.latency_ms:.0f} ms\n")
    for job in result.jobs:
        posting = job.posting
        location = f" — {posting.location}" if posting.location else ""
        print(f"{job.rank}. {posting.title}")
        print(f"   {posting.company}{location}  [{posting.seniority}]")
        print(f"   {job.job_id}  score={job.score:.5f}")
        if posting.url:
            print(f"   {posting.url}")
        print()
    return 0


def _ask(args: Any) -> int:
    return asyncio.run(_ask_async(args.message))


async def _ask_async(message: str) -> int:
    import secrets

    from careerlens.api.dependencies import AppContainer

    container = AppContainer.build(get_settings())
    if container.answer_turn is None:
        print(f"error: {container.index_error or 'index unavailable'}", file=sys.stderr)
        return 1

    try:
        result = await container.answer_turn.execute(
            message=message,
            session_id=f"cli_{secrets.token_hex(4)}",
            request_id=secrets.token_hex(8),
        )
    finally:
        await container.aclose()

    print(result.answer)
    if result.citations:
        print("\nSources:")
        for citation in result.citations:
            print(f"  [{citation.rank}] {citation.title} — {citation.company}")
            print(f"      {citation.job_id}")

    flags = []
    if not result.grounded:
        flags.append("UNGROUNDED (answer withheld)")
    if result.degraded:
        flags.append(f"degraded: {result.degraded_reason}")
    print(
        f"\n[{result.strategy}] {result.latency_ms:.0f} ms · "
        f"${result.cost_usd:.5f} · {result.model_calls} model calls"
        + (f" · {'; '.join(flags)}" if flags else "")
    )
    return 0


def _config(args: Any) -> int:  # noqa: ARG001
    settings = get_settings()
    print(f"version      {__version__}")
    print(f"environment  {settings.environment}")
    print(f"provider     {settings.llm.provider}")
    print(f"roles        {settings.llm.roles}")
    print(f"corpus       {settings.corpus_path}")
    print(f"index        {settings.index_dir}")
    print(f"fingerprint  {settings.index_fingerprint}")
    print(
        f"embedder     {settings.retrieval.embedding_model} "
        f"({settings.retrieval.embedding_backend})"
    )
    print(
        f"hybrid       {settings.retrieval.hybrid_enabled}  "
        f"rerank={settings.retrieval.rerank_enabled}"
    )
    print(f"top_k_jobs   {settings.retrieval.top_k_jobs}")
    print(
        f"budget       ${settings.llm.request_cost_budget_usd}/request, "
        f"{settings.llm.request_token_budget} tokens"
    )
    print(f"auth         {'enabled' if settings.api.api_keys else 'DISABLED'}")
    return 0


def _doctor(args: Any) -> int:  # noqa: ARG001
    """Check the things that actually go wrong, and say how to fix each."""
    settings = get_settings()
    problems = 0

    def check(label: str, ok: bool, remedy: str = "") -> None:
        nonlocal problems
        print(f"  [{'ok' if ok else 'FAIL'}] {label}")
        if not ok:
            problems += 1
            if remedy:
                print(f"         -> {remedy}")

    print("Configuration")
    check(
        f"corpus present ({settings.corpus_path.name})",
        settings.corpus_path.is_file(),
        "Run `make sample` or point CAREERLENS_CORPUS_PATH at a corpus.",
    )
    check(
        f"provider credential ({settings.llm.provider})",
        settings.llm.provider == "fake"
        or bool(settings.api_key_for(settings.llm.provider)),
        "Set OPENAI_API_KEY in .env, or CAREERLENS_LLM__PROVIDER=fake.",
    )

    print("\nPrompts")
    try:
        from careerlens.llm.prompts import get_registry

        check(f"{len(get_registry())} templates load", True)
    except CareerLensError as exc:
        check("templates load", False, str(exc))

    print("\nIndex")
    try:
        from careerlens.retrieval.indexing import open_index

        index = open_index(settings)
        check(f"vector index ({index.size:,} chunks)", index.size > 0)
        check(
            "lexical index (BM25)",
            index.hybrid_available,
            "Rebuild with `make index` to restore hybrid retrieval.",
        )
        check(
            "fingerprint matches config",
            index.fingerprint == settings.index_fingerprint,
        )
    except CareerLensError as exc:
        check("index available", False, f"{exc.message} — run `make index`")

    print("\nEvaluation assets")
    try:
        from careerlens.evaluation import load_answer_cases, load_retrieval_cases
        from careerlens.evaluation.datasets import ANSWER_DATASET, RETRIEVAL_DATASET

        retrieval = load_retrieval_cases(
            settings.evaluation.dataset_dir / RETRIEVAL_DATASET
        )
        answers = load_answer_cases(settings.evaluation.dataset_dir / ANSWER_DATASET)
        check(f"{len(retrieval)} retrieval cases, {len(answers)} answer cases", True)
    except CareerLensError as exc:
        check("golden datasets load", False, str(exc))

    verdict = "All checks passed." if problems == 0 else f"{problems} problem(s) found."
    print(f"\n{verdict}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
