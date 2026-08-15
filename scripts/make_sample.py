#!/usr/bin/env python
"""Draw a committed sample corpus from the full export.

The full corpus is a 76 MB scraped export. It is not source and it is
git-ignored: committing it made the repository 27 MB of git objects and made a
clone slow for no benefit.

A small stratified sample *is* committed, so that a clean checkout can build an
index, run the retrieval evaluation, and serve real answers with one command.
That matters more than it sounds: an evaluation harness nobody can run is
decoration.

Sampling is stratified by job function and seniority and seeded, so the sample
is reproducible and covers the query space the golden set exercises rather than
being 200 copies of whatever sorts first.

    uv run python scripts/make_sample.py --source data/raw/jobs.csv --size 400
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from careerlens.config import get_settings
from careerlens.retrieval.cleaning import clean_description
from careerlens.retrieval.ingestion import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
)

DEFAULT_OUTPUT = Path("data/samples/jobs_sample.csv")
#: Description length written to the sample. Full descriptions run to 10k+
#: characters; capping keeps the committed file small while leaving each posting
#: long enough to chunk realistically.
MAX_DESCRIPTION_CHARS = 6_000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to the full corpus CSV.",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Where to write the sample."
    )
    parser.add_argument("--size", type=int, default=400, help="Postings to sample.")
    parser.add_argument("--seed", type=int, default=20240817, help="Sampling seed.")
    args = parser.parse_args(argv)

    if not args.source.is_file():
        print(f"error: {args.source} not found", file=sys.stderr)
        return 1

    import pandas as pd

    settings = get_settings()
    columns = [*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS]

    print(f"Reading {args.source} ...")
    frames = []
    reader = pd.read_csv(
        args.source,
        chunksize=5000,
        dtype=str,
        keep_default_na=False,
        on_bad_lines="warn",
    )
    for frame in reader:
        available = [c for c in columns if c in frame.columns]
        frames.append(frame[available])
    corpus = pd.concat(frames, ignore_index=True)
    print(f"  {len(corpus):,} rows")

    # Keep only rows that would survive ingestion, so the sample does not
    # advertise 400 postings that reduce to 250 once cleaned.
    min_chars = settings.chunking.min_document_chars
    usable = corpus[
        corpus["description"]
        .fillna("")
        .map(lambda d: len(clean_description(d)) >= min_chars * 2)
        & corpus["title"].fillna("").str.strip().ne("")
        & corpus["company"].fillna("").str.strip().ne("")
    ].copy()
    print(f"  {len(usable):,} usable after cleaning")

    if usable.empty:
        print("error: no usable rows", file=sys.stderr)
        return 1

    sample = _stratified_sample(usable, size=args.size, seed=args.seed)
    sample["description"] = sample["description"].map(
        lambda d: str(d)[:MAX_DESCRIPTION_CHARS]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.output, index=False)

    size_mb = args.output.stat().st_size / 1_048_576
    print(f"\nWrote {len(sample):,} postings to {args.output} ({size_mb:.1f} MB)")
    print("\nStrata:")
    for column in ("Job function", "Seniority level"):
        if column in sample.columns:
            counts = sample[column].fillna("(none)").value_counts().head(8)
            print(f"  {column}:")
            for value, count in counts.items():
                print(f"    {str(value)[:40]:<42} {count:>4}")
    return 0


def _stratified_sample(frame, *, size: int, seed: int):  # type: ignore[no-untyped-def]
    """Sample proportionally across (job function, seniority) strata.

    Proportional rather than uniform: a uniform draw over strata would
    over-represent the rare ones and produce a corpus whose composition does not
    resemble the real one, which would make retrieval metrics measured on it
    misleading.
    """
    function_column = "Job function" if "Job function" in frame.columns else None
    seniority_column = "Seniority level" if "Seniority level" in frame.columns else None

    if function_column is None and seniority_column is None:
        return frame.sample(n=min(size, len(frame)), random_state=seed)

    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in frame.iterrows():
        key = (
            str(row.get(function_column, "") or "unknown")[:40],
            str(row.get(seniority_column, "") or "unknown")[:40],
        )
        strata[key].append(index)

    total = len(frame)
    selected: list[int] = []
    import random

    # Reproducible sampling, not cryptography.
    rng = random.Random(seed)  # noqa: S311

    for key in sorted(strata):
        members = strata[key]
        # At least one from every stratum, so rare functions still appear.
        quota = max(1, round(size * len(members) / total))
        selected.extend(rng.sample(members, min(quota, len(members))))

    rng.shuffle(selected)
    return frame.loc[selected[:size]].reset_index(drop=True)


if __name__ == "__main__":
    raise SystemExit(main())
