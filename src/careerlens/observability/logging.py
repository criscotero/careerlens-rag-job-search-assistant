"""Structured logging.

Two formatters over the standard library: a JSON one for production log
shipping, and a readable one for local work. Both automatically attach the
ambient trace context (request id, trace id, use case) so a call site never has
to thread identifiers through by hand.

Privacy: `redact()` masks emails, phone numbers, and long opaque tokens. It is
applied to any value passed through the `extra={"fields": ...}` channel when
`security.redact_pii_in_logs` is on. Prompt and completion bodies are only
logged when `observability.log_prompts` is explicitly enabled, which production
start-up refuses.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Mapping
from typing import Any, ClassVar

from careerlens.observability.tracing import current_trace

_CONFIGURED = False

#: Fields the stdlib puts on every record; anything else is caller-supplied.
_STANDARD_ATTRS = frozenset(
    [
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    ]
)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\s().-]?){9,15}\d(?!\d)")
#: Anything that looks like an API key or bearer token.
_SECRET_RE = re.compile(
    r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{12,}|\bBearer\s+[A-Za-z0-9._-]{12,}",
    re.IGNORECASE,
)


def redact(value: Any, *, max_len: int = 512) -> Any:
    """Mask PII and credentials in a value destined for a log record.

    Recurses through mappings and sequences. Strings are truncated to `max_len`
    so that a stray resume cannot flood the log pipeline.
    """
    if isinstance(value, str):
        cleaned = _SECRET_RE.sub("[redacted-secret]", value)
        cleaned = _EMAIL_RE.sub("[redacted-email]", cleaned)
        cleaned = _PHONE_RE.sub("[redacted-phone]", cleaned)
        if len(cleaned) > max_len:
            cleaned = f"{cleaned[:max_len]}... [{len(cleaned)} chars total]"
        return cleaned
    if isinstance(value, Mapping):
        return {k: redact(v, max_len=max_len) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [redact(v, max_len=max_len) for v in value]
    return value


class _ContextFilter(logging.Filter):
    """Attach the ambient trace context to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        trace = current_trace()
        for key, value in trace.items():
            if not hasattr(record, key):
                setattr(record, key, value)
        return True


def _extra_fields(record: logging.LogRecord) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD_ATTRS and not key.startswith("_")
    }


class JsonFormatter(logging.Formatter):
    """One JSON object per line, suitable for any log shipper."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(_extra_fields(record))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # `default=str` keeps a stray Path or Enum from killing the log line.
        return json.dumps(payload, default=str, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """Human-readable single line: timestamp, level, logger, message, fields."""

    _COLOURS: ClassVar[dict[str, str]] = {
        "DEBUG": "\033[36m",
        "INFO": "\033[32m",
        "WARNING": "\033[33m",
        "ERROR": "\033[31m",
        "CRITICAL": "\033[1;31m",
    }
    _RESET: ClassVar[str] = "\033[0m"

    def __init__(self, *, colour: bool = True) -> None:
        super().__init__()
        self.colour = colour

    def format(self, record: logging.LogRecord) -> str:
        level = record.levelname
        if self.colour:
            level = f"{self._COLOURS.get(level, '')}{level:<8}{self._RESET}"
        else:
            level = f"{level:<8}"

        fields = _extra_fields(record)
        # request_id is the one identifier worth seeing on every line.
        request_id = fields.pop("request_id", None)
        prefix = f"[{str(request_id)[:8]}] " if request_id else ""
        rendered = " ".join(f"{k}={v}" for k, v in sorted(fields.items()))
        suffix = f"  {rendered}" if rendered else ""

        line = (
            f"{self.formatTime(record, '%H:%M:%S')} {level} "
            f"{record.name}: {prefix}{record.getMessage()}{suffix}"
        )
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def configure_logging(
    *,
    level: str = "INFO",
    fmt: str = "json",
    force: bool = False,
) -> None:
    """Install the root handler. Idempotent unless `force` is set."""
    global _CONFIGURED  # noqa: PLW0603 - logging config is process-wide
    if _CONFIGURED and not force:
        return

    handler = logging.StreamHandler(sys.stderr)
    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(ConsoleFormatter(colour=sys.stderr.isatty()))
    handler.addFilter(_ContextFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    # These libraries log at INFO on every request or model load.
    for noisy in ("httpx", "httpcore", "chromadb", "urllib3", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


class StructuredLogger:
    """A logger that takes structured fields as keyword arguments.

    ``log.info("indexed", chunks=812, seconds=4.1)`` rather than string
    interpolation, so fields stay queryable downstream.

    Composition over inheritance: an earlier version subclassed
    `logging.LoggerAdapter` and widened `process()`, which type-checks as an
    incompatible override and made every call site an `arg-type` error under
    strict mypy. Wrapping a `Logger` gives the same behaviour with a signature
    that is honest about what it accepts.
    """

    __slots__ = ("_logger",)

    #: Keyword arguments that belong to `logging`, not to the caller's fields.
    _RESERVED: ClassVar[frozenset[str]] = frozenset(
        {"exc_info", "stack_info", "stacklevel", "extra"}
    )

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    def isEnabledFor(self, level: int) -> bool:  # noqa: N802 - logging's spelling
        return self._logger.isEnabledFor(level)

    def _log(self, level: int, message: str, fields: dict[str, Any]) -> None:
        # Cheap exit before any redaction work when the level is filtered out.
        if not self._logger.isEnabledFor(level):
            return

        passthrough = {k: fields.pop(k) for k in list(fields) if k in self._RESERVED}
        extra = dict(passthrough.pop("extra", {}) or {})

        if fields:
            try:
                from careerlens.config import get_settings

                should_redact = get_settings().security.redact_pii_in_logs
            except Exception:  # logging must never break the application
                should_redact = True
            redacted = redact(fields) if should_redact else fields
            extra.update(redacted if isinstance(redacted, dict) else {})

        self._logger.log(
            level,
            message,
            extra=extra,
            # +2: this frame and the debug/info/... wrapper, so the record
            # points at the real call site rather than at this module.
            stacklevel=passthrough.pop("stacklevel", 1) + 2,
            **passthrough,
        )

    def debug(self, message: str, **fields: Any) -> None:
        self._log(logging.DEBUG, message, fields)

    def info(self, message: str, **fields: Any) -> None:
        self._log(logging.INFO, message, fields)

    def warning(self, message: str, **fields: Any) -> None:
        self._log(logging.WARNING, message, fields)

    def error(self, message: str, **fields: Any) -> None:
        self._log(logging.ERROR, message, fields)

    def exception(self, message: str, **fields: Any) -> None:
        """Log at ERROR with the active exception's traceback attached."""
        fields.setdefault("exc_info", True)
        self._log(logging.ERROR, message, fields)


def get_logger(name: str) -> StructuredLogger:
    """Return a logger that accepts structured fields as keyword arguments."""
    return StructuredLogger(logging.getLogger(name))
