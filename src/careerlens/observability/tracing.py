"""Ambient trace context and lightweight spans.

This is intentionally *not* OpenTelemetry. The system has one process and a
handful of interesting operations; a contextvar carrying a request id plus a
span timer gives the causal chain we need at a fraction of the setup cost. The
`span()` API mirrors OTel's shape closely enough that swapping in a real
exporter later is a change inside this module.

Every span emits a structured log line on exit carrying its duration, its
attributes, and its outcome, so a single request's LLM calls, retrievals, and
tool invocations can be reconstructed from logs alone by grepping request_id.
"""

from __future__ import annotations

import contextlib
import time
import uuid
from collections.abc import Iterator, MutableMapping
from contextvars import ContextVar, Token
from typing import Any

#: Fields propagated onto every log record emitted inside the context.
#: Default is None, not {}: a mutable ContextVar default is one shared
#: object, so an accidental in-place mutation would leak across requests.
_TRACE: ContextVar[dict[str, Any] | None] = ContextVar("careerlens_trace", default=None)


def current_trace() -> dict[str, Any]:
    """The trace fields currently in scope (never None)."""
    return dict(_TRACE.get() or {})


def new_request_id() -> str:
    return uuid.uuid4().hex


@contextlib.contextmanager
def request_context(
    *,
    request_id: str | None = None,
    **fields: Any,
) -> Iterator[str]:
    """Bind a request id (and any other stable fields) for the enclosed block.

    Nested calls merge rather than replace, so a use case can add
    `use_case="search_jobs"` without losing the request id set by the API layer.
    """
    rid = request_id or new_request_id()
    token: Token[dict[str, Any] | None] = _TRACE.set(
        {**(_TRACE.get() or {}), "request_id": rid, **fields}
    )
    try:
        yield rid
    finally:
        _TRACE.reset(token)


@contextlib.contextmanager
def bind(**fields: Any) -> Iterator[None]:
    """Add fields to the ambient context for the enclosed block."""
    token = _TRACE.set({**(_TRACE.get() or {}), **fields})
    try:
        yield
    finally:
        _TRACE.reset(token)


class Span:
    """A timed operation. Attributes set on it are logged when it closes."""

    __slots__ = ("_elapsed_ms", "_start", "_status", "attributes", "name")

    def __init__(self, name: str, attributes: MutableMapping[str, Any]) -> None:
        self.name = name
        self.attributes: MutableMapping[str, Any] = attributes
        self._start = time.perf_counter()
        self._elapsed_ms: float | None = None
        self._status = "ok"

    def set(self, **attributes: Any) -> None:
        """Attach attributes discovered while the operation was running."""
        self.attributes.update(attributes)

    @property
    def elapsed_ms(self) -> float:
        if self._elapsed_ms is not None:
            return self._elapsed_ms
        return (time.perf_counter() - self._start) * 1000.0

    @property
    def status(self) -> str:
        return self._status

    def _finish(self, status: str) -> None:
        self._elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self._status = status


@contextlib.contextmanager
def span(name: str, **attributes: Any) -> Iterator[Span]:
    """Time an operation and log its outcome.

    Exceptions are logged with `status="error"` and the error class, then
    re-raised: spans observe, they never swallow.
    """
    # Imported here to avoid a circular import at module load: logging.py reads
    # the trace context from this module.
    from careerlens.observability.logging import get_logger

    log = get_logger("careerlens.trace")
    active = Span(name, dict(attributes))
    with bind(span=name):
        try:
            yield active
        except Exception as exc:
            active._finish("error")
            log.warning(
                "span.error",
                span_name=name,
                duration_ms=round(active.elapsed_ms, 2),
                status="error",
                error_type=type(exc).__name__,
                **dict(active.attributes),
            )
            raise
        else:
            active._finish("ok")
            log.info(
                "span.ok",
                span_name=name,
                duration_ms=round(active.elapsed_ms, 2),
                status="ok",
                **dict(active.attributes),
            )
