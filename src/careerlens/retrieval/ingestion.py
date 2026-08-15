"""Corpus ingestion: CSV rows in, validated `JobPosting` objects out.

The source is a scraped LinkedIn export with 18 columns, doubly-escaped HTML in
the description, inconsistent seniority labels, and a meaningful fraction of
rows that are not usable postings at all. Ingestion is where all of that is
dealt with, once, so that nothing downstream has to.

Rejections are counted by reason rather than silently dropped. "Indexed 6,213 of
7,172 postings; 704 had no usable description, 255 were duplicates" is an
operational fact worth knowing -- a sudden change in that ratio means the
upstream export changed shape.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from careerlens.config import ChunkingSettings
from careerlens.domain.models import JobPosting
from careerlens.domain.services import (
    infer_work_mode,
    normalise_employment_type,
    normalise_seniority,
)
from careerlens.exceptions import IngestionError
from careerlens.observability import get_logger
from careerlens.retrieval.cleaning import (
    clean_description,
    clean_field,
    looks_like_boilerplate,
)

log = get_logger(__name__)

#: Columns the loader needs. The export carries more; the rest are unused and
#: deliberately not indexed (see docs/decisions/0003 on context economy).
REQUIRED_COLUMNS: tuple[str, ...] = (
    "title",
    "company",
    "description",
    "location",
    "post_url",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "Employment type",
    "Seniority level",
    "Industries",
    "Job function",
    "date",
    "post_id",
    "sal_low",
    "sal_high",
)


@dataclass(slots=True)
class IngestionReport:
    """What happened during a load. Printed by `scripts/ingest.py`."""

    total_rows: int = 0
    accepted: int = 0
    rejected: Counter[str] = field(default_factory=Counter)

    @property
    def rejection_rate(self) -> float:
        return sum(self.rejected.values()) / self.total_rows if self.total_rows else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "accepted": self.accepted,
            "rejected": sum(self.rejected.values()),
            "rejection_rate": round(self.rejection_rate, 4),
            "reasons": dict(self.rejected.most_common()),
        }


def load_postings(
    path: Path,
    *,
    chunking: ChunkingSettings,
    limit: int | None = None,
) -> tuple[list[JobPosting], IngestionReport]:
    """Read the corpus and return validated postings plus a report.

    `limit` caps the number of *accepted* postings, not rows read, so a
    development subset is a real sample rather than whatever survived the first
    N rows.
    """
    if not path.is_file():
        raise IngestionError(
            "Corpus file not found",
            path=str(path),
            hint="Run `make sample` to generate the committed sample corpus.",
        )

    import pandas as pd

    report = IngestionReport()
    postings: list[JobPosting] = []
    seen_ids: set[str] = set()
    # Content hash -> job_id. The export contains the same posting listed by
    # several agencies; indexing all of them wastes retrieval slots on
    # duplicates that the user sees as one job.
    seen_content: dict[str, str] = {}

    for frame in _read_frames(path, pd):
        _validate_columns(frame.columns, path)
        for row in frame.to_dict(orient="records"):
            report.total_rows += 1
            posting, reason = _build_posting(row, chunking=chunking)

            if posting is None:
                report.rejected[reason or "unknown"] += 1
                continue
            if posting.job_id in seen_ids:
                report.rejected["duplicate_id"] += 1
                continue

            fingerprint = _content_fingerprint(posting)
            if fingerprint in seen_content:
                report.rejected["duplicate_content"] += 1
                continue

            seen_ids.add(posting.job_id)
            seen_content[fingerprint] = posting.job_id
            postings.append(posting)
            report.accepted += 1

            if limit is not None and report.accepted >= limit:
                log.info("ingestion.limit_reached", limit=limit)
                return postings, report

    return postings, report


def _read_frames(path: Path, pd: Any) -> Iterator[Any]:
    """Stream the CSV in chunks.

    The full export is 76 MB with embedded JSON and quoted newlines; reading it
    whole costs well over a gigabyte of resident memory once pandas widens the
    object columns. Chunked reads keep ingestion runnable on a laptop and in a
    small container.
    """
    try:
        reader = pd.read_csv(
            path,
            chunksize=2000,
            dtype=str,
            keep_default_na=False,
            na_values=[""],
            on_bad_lines="warn",
        )
    except Exception as exc:
        raise IngestionError("Could not read the corpus CSV", path=str(path)) from exc

    yield from reader


def _validate_columns(columns: Any, path: Path) -> None:
    present = set(columns)
    missing = [c for c in REQUIRED_COLUMNS if c not in present]
    if missing:
        raise IngestionError(
            "Corpus is missing required columns",
            path=str(path),
            missing=missing,
            found=sorted(present)[:20],
        )


def _build_posting(
    row: dict[str, Any], *, chunking: ChunkingSettings
) -> tuple[JobPosting | None, str | None]:
    """Validate and normalise one row. Returns `(posting, rejection_reason)`."""
    title = clean_field(row.get("title"))
    company = clean_field(row.get("company"))
    if not title:
        return None, "missing_title"
    if not company:
        return None, "missing_company"

    description = clean_description(row.get("description"))
    if not description:
        return None, "missing_description"
    if looks_like_boilerplate(description, min_chars=chunking.min_document_chars):
        return None, "description_too_short"

    location = clean_field(row.get("location"))
    url = str(row.get("post_url") or "").strip()

    return (
        JobPosting(
            job_id=_job_id_for(row, title=title, company=company),
            title=title,
            company=company,
            location=location,
            description=description,
            url=url,
            seniority=normalise_seniority(row.get("Seniority level"), title=title),
            employment_type=normalise_employment_type(row.get("Employment type")),
            work_mode=infer_work_mode(location, description),
            industry=clean_field(row.get("Industries")),
            job_function=clean_field(row.get("Job function")),
            posted_date=str(row.get("date") or "")[:10],
            salary_low=_to_float(row.get("sal_low")),
            salary_high=_to_float(row.get("sal_high")),
        ),
        None,
    )


def _job_id_for(row: dict[str, Any], *, title: str, company: str) -> str:
    """A stable id for a posting.

    Prefers the export's own `post_id`. Falls back to a hash of
    title+company+url, which is stable across re-exports as long as those fields
    are -- unlike the row number the previous implementation used, which shifted
    every posting's identity whenever a row was added upstream, silently
    invalidating every stored citation.
    """
    post_id = str(row.get("post_id") or "").strip()
    if post_id and post_id.lower() not in {"nan", "none"}:
        return f"job-{post_id}"

    url = str(row.get("post_url") or "").strip()
    digest = hashlib.sha1(  # noqa: S324 - identity, not security
        f"{title}|{company}|{url}".encode()
    ).hexdigest()[:16]
    return f"job-{digest}"


def _content_fingerprint(posting: JobPosting) -> str:
    """Hash of the fields that identify a posting as the same opening.

    The first 600 characters of the description rather than all of it: agencies
    republish the same role with a different footer, and a whole-body hash would
    treat those as distinct.
    """
    payload = (
        f"{posting.title.lower()}|{posting.company.lower()}|"
        f"{posting.description[:600].lower()}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    # The export encodes "unknown" as 0 and has a few negative artefacts.
    return number if number > 0 else None
