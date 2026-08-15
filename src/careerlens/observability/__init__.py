"""Structured logging, metrics, and trace context.

Import from here rather than from the submodules so the wiring stays in one
place::

    from careerlens.observability import get_logger, span, request_context
"""

from careerlens.observability.logging import (
    configure_logging,
    get_logger,
    redact,
)
from careerlens.observability.metrics import (
    METRICS_CONTENT_TYPE,
    record_agent_iteration,
    record_llm_call,
    record_retrieval,
    record_tool_call,
    render_metrics,
)
from careerlens.observability.tracing import (
    current_trace,
    request_context,
    span,
)

__all__ = [
    "METRICS_CONTENT_TYPE",
    "configure_logging",
    "current_trace",
    "get_logger",
    "record_agent_iteration",
    "record_llm_call",
    "record_retrieval",
    "record_tool_call",
    "redact",
    "render_metrics",
    "request_context",
    "span",
]
