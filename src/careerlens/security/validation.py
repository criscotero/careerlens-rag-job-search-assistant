"""Input validation at the trust boundary.

Everything a user can send is bounded and checked before it reaches an
expensive component. Size limits here are not defensive ceremony -- an unbounded
resume becomes an unbounded prompt, which becomes an unbounded bill.

PDF handling is the highest-risk input path: a parser processing attacker-
controlled binary data. It is bounded by size, page count, and extracted
characters, and the parse itself is wrapped so a malformed file produces a clean
`DocumentParseError` rather than an unhandled exception from deep inside pypdf.
"""

from __future__ import annotations

import re
from typing import BinaryIO

from careerlens.exceptions import DocumentParseError, ValidationError
from careerlens.observability import get_logger
from careerlens.security.sanitization import truncate_middle

log = get_logger(__name__)

#: Bounds on PDF parsing. A resume is a handful of pages; anything claiming 500
#: is either not a resume or is trying to exhaust the parser.
MAX_PDF_PAGES = 30
MAX_PDF_BYTES = 10 * 1024 * 1024
PDF_MAGIC = b"%PDF-"

_WHITESPACE_RE = re.compile(r"[ \t]{3,}")
_NEWLINES_RE = re.compile(r"\n{3,}")


def validate_query(text: str, *, max_chars: int = 2_000) -> str:
    """Validate and normalise a user message."""
    if not isinstance(text, str):
        raise ValidationError("Query must be a string", got=type(text).__name__)

    cleaned = text.strip()
    if not cleaned:
        raise ValidationError("Query must not be empty")
    if len(cleaned) > max_chars:
        raise ValidationError(
            "Query is too long",
            length=len(cleaned),
            max_chars=max_chars,
        )
    return cleaned


def validate_resume_text(text: str, *, max_chars: int = 20_000) -> str:
    """Validate extracted resume text, truncating rather than rejecting.

    Rejecting a 25,000-character CV would be user-hostile for no security gain --
    the risk is unbounded cost, and truncation addresses that directly while
    still producing a usable profile.
    """
    if not isinstance(text, str):
        raise ValidationError("Resume text must be a string", got=type(text).__name__)

    cleaned = text.strip()
    if len(cleaned) < 50:
        raise ValidationError(
            "Resume text is too short to extract a profile from",
            length=len(cleaned),
        )
    if len(cleaned) > max_chars:
        log.info("resume.truncated", original_chars=len(cleaned), max_chars=max_chars)
        cleaned = truncate_middle(cleaned, max_chars=max_chars)
    return cleaned


def extract_text_from_pdf(
    stream: BinaryIO,
    *,
    max_pages: int = MAX_PDF_PAGES,
    max_bytes: int = MAX_PDF_BYTES,
) -> str:
    """Extract text from a resume PDF.

    Raises `DocumentParseError` for anything unusable, including image-only
    scans -- pypdf does no OCR, and returning an empty string there would send
    an empty resume through the whole pipeline and produce a confidently wrong
    profile. Failing loudly is the correct behaviour.
    """
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(0)
    except (AttributeError, OSError, ValueError) as exc:
        raise DocumentParseError("The uploaded file could not be read") from exc

    if size == 0:
        raise DocumentParseError("The uploaded file is empty")
    if size > max_bytes:
        raise DocumentParseError(
            "The uploaded file is too large",
            size_bytes=size,
            max_bytes=max_bytes,
        )

    # Check the magic bytes before handing anything to the parser: a mislabelled
    # or hostile upload should be rejected by a four-byte comparison, not by the
    # PDF parser's error handling.
    header = stream.read(len(PDF_MAGIC))
    stream.seek(0)
    if header != PDF_MAGIC:
        raise DocumentParseError("The uploaded file is not a PDF")

    try:
        reader = PdfReader(stream)
        pages = reader.pages
    except (PdfReadError, OSError, ValueError) as exc:
        raise DocumentParseError("The file could not be parsed as a PDF") from exc
    except Exception as exc:
        raise DocumentParseError("The file could not be parsed as a PDF") from exc

    page_count = len(pages)
    if page_count == 0:
        raise DocumentParseError("The PDF has no readable pages")
    if page_count > max_pages:
        raise DocumentParseError(
            "The PDF has too many pages to be a resume",
            pages=page_count,
            max_pages=max_pages,
        )

    fragments: list[str] = []
    for index, page in enumerate(pages):
        try:
            fragments.append(page.extract_text() or "")
        except Exception:
            # One unreadable page in an otherwise good document should not lose
            # the document. Losing all of them is caught by the emptiness check.
            log.warning("pdf.page_unreadable", page=index)

    text = normalise_extracted_text("\n".join(fragments))
    if not text.strip():
        raise DocumentParseError(
            "No text could be extracted from the PDF",
            hint="Scanned or image-only documents are not supported.",
            pages=page_count,
        )
    return text


def normalise_extracted_text(text: str) -> str:
    """Tidy PDF extraction artefacts.

    PDF text extraction produces column-alignment runs of spaces and page-break
    newline clusters. Left in, they consume tokens and fragment the phrases the
    extraction model needs to see intact.
    """
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    cleaned = _NEWLINES_RE.sub("\n\n", cleaned)
    return "\n".join(line.rstrip() for line in cleaned.split("\n")).strip()


def validate_job_id(job_id: str) -> str:
    """Validate a job id supplied by a client or produced by a model.

    Constrained to the character set `ingestion._job_id_for` generates. A model
    that returns something else has hallucinated it, and a client that sends
    something else is probing.
    """
    if not isinstance(job_id, str):
        raise ValidationError("job_id must be a string", got=type(job_id).__name__)
    cleaned = job_id.strip()
    if not cleaned or len(cleaned) > 128:
        raise ValidationError("job_id has an invalid length", length=len(cleaned))
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", cleaned):
        raise ValidationError("job_id contains invalid characters", job_id=cleaned[:64])
    return cleaned


def validate_session_id(session_id: str | None) -> str | None:
    """Validate a client-supplied conversation id.

    Session ids index server-side conversation state, so an unconstrained value
    is a path-traversal and cache-poisoning surface even with an in-memory store.
    """
    if session_id is None:
        return None
    cleaned = session_id.strip()
    if not cleaned:
        return None
    if len(cleaned) > 64 or not re.fullmatch(r"[A-Za-z0-9_-]+", cleaned):
        raise ValidationError("session_id has an invalid format")
    return cleaned
