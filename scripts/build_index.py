#!/usr/bin/env python
"""Build the retrieval index.

    uv run python scripts/build_index.py                 # committed sample
    uv run python scripts/build_index.py --reset         # rebuild from scratch
    uv run python scripts/build_index.py --corpus data/raw/jobs.csv --limit 2000

Equivalent to `careerlens index`. This is a thin wrapper over the same library
function, not a second implementation: the CLI used to import *this file*, which
only worked when the working directory happened to be the repository root, and
`careerlens index` died with `ModuleNotFoundError: No module named 'scripts'`
anywhere else. The dependency now points the other way.

Builds both indexes -- vector and BM25 -- in one pass and stamps the collection
with a fingerprint covering the embedding model, dimension, distance metric and
chunking parameters. Query-time code refuses to run against a mismatched
fingerprint, which is what prevents the silent failure where changing the
embedding model produces confident nonsense instead of an error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from careerlens.cli import _index
from careerlens.config import get_settings
from careerlens.exceptions import CareerLensError
from careerlens.observability import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=None, help="Corpus CSV.")
    parser.add_argument(
        "--limit", type=int, default=None, help="Index at most N postings."
    )
    parser.add_argument(
        "--reset", action="store_true", help="Drop the collection before indexing."
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs.")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(
        level="WARNING" if args.quiet else "INFO",
        fmt=settings.observability.log_format,
        force=True,
    )

    print(f"Corpus:     {args.corpus or settings.corpus_path}")
    print(f"Index:      {settings.index_dir}")
    print(f"Collection: {settings.retrieval.collection}")
    print(
        f"Embedder:   {settings.retrieval.embedding_model} "
        f"({settings.retrieval.embedding_backend})"
    )
    print(
        f"Chunking:   {settings.chunking.chunk_size}/"
        f"{settings.chunking.chunk_overlap} chars"
    )
    print()

    try:
        return _index(args)
    except CareerLensError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
