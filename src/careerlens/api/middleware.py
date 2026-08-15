"""HTTP middleware: request context, body limits, rate limiting, access logs."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from careerlens.exceptions import RateLimitedError
from careerlens.observability import get_logger
from careerlens.observability.tracing import new_request_id, request_context

log = get_logger(__name__)

#: Header used to accept and return a request id.
REQUEST_ID_HEADER = "X-Request-ID"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns a request id and binds it to the logging context.

    An inbound `X-Request-ID` is honoured so a trace can be followed across a
    gateway, but it is length-capped and character-filtered: it ends up in log
    records, and an unsanitised value there is a log-injection vector.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        supplied = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = (
            supplied[:64]
            if supplied and supplied.replace("-", "").replace("_", "").isalnum()
            else new_request_id()
        )
        request.state.request_id = request_id
        started = time.perf_counter()

        with request_context(
            request_id=request_id,
            path=request.url.path,
            method=request.method,
        ):
            try:
                response = await call_next(request)
            except Exception:
                # Logged here with full context; the exception handler turns it
                # into a safe client response.
                log.exception(
                    "http.unhandled",
                    duration_ms=round((time.perf_counter() - started) * 1000, 2),
                )
                raise

            duration_ms = (time.perf_counter() - started) * 1000
            response.headers[REQUEST_ID_HEADER] = request_id

            # Health and metrics scrapes would otherwise dominate the log volume.
            if request.url.path not in {"/health", "/metrics", "/ready"}:
                log.info(
                    "http.request",
                    status_code=response.status_code,
                    duration_ms=round(duration_ms, 2),
                )
            return response


class BodySizeLimitMiddleware(BaseHTTPMiddleware):
    """Rejects oversized bodies before they are read into memory.

    Checks `Content-Length` up front rather than counting bytes as they stream:
    the point is to avoid buffering a large body at all. A chunked request
    without the header still passes here and is bounded downstream by the
    upload-specific limit in the resume route.
    """

    def __init__(self, app: Any, *, max_bytes: int) -> None:
        super().__init__(app)
        self._max_bytes = max_bytes

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        # Multipart uploads are bounded by the route's own, larger limit.
        content_type = request.headers.get("content-type", "")
        if not content_type.startswith("multipart/"):
            declared = request.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > self._max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error_code": "request_too_large",
                        "message": "Request body exceeds the configured limit",
                        "request_id": getattr(request.state, "request_id", ""),
                        "details": {"max_bytes": self._max_bytes},
                    },
                )
        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window per-caller rate limit.

    This is a cost control as much as an abuse control: one chat request can
    make several model calls, so an unthrottled client is an unthrottled bill.

    In-process and therefore per-replica. That is correct for the single-replica
    deployment this targets and explicitly not correct behind a load balancer,
    where the limit would multiply by the replica count -- documented in
    docs/architecture.md rather than solved with a Redis dependency that the
    current shape does not justify.
    """

    def __init__(
        self,
        app: Any,
        *,
        per_minute: int,
        burst: int,
        exempt_paths: frozenset[str] = frozenset({"/health", "/ready", "/metrics"}),
    ) -> None:
        super().__init__(app)
        self._per_minute = per_minute
        self._burst = burst
        self._exempt = exempt_paths
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if self._per_minute <= 0 or request.url.path in self._exempt:
            return await call_next(request)

        caller = self._identify(request)
        now = time.monotonic()
        window = self._hits[caller]

        while window and now - window[0] > 60.0:
            window.popleft()

        if len(window) >= self._per_minute + self._burst:
            retry_after = max(1, int(60.0 - (now - window[0])))
            log.warning("http.rate_limited", caller=caller, hits=len(window))
            return JSONResponse(
                status_code=429,
                content={
                    # From the exception class, so the wire contract and the
                    # declared error hierarchy cannot drift apart.
                    "error_code": RateLimitedError.error_code,
                    "message": "Too many requests. Please slow down.",
                    "request_id": getattr(request.state, "request_id", ""),
                    "details": {"retry_after_seconds": retry_after},
                },
                headers={"Retry-After": str(retry_after)},
            )

        window.append(now)
        self._prune(now)
        return await call_next(request)

    @staticmethod
    def _identify(request: Request) -> str:
        """Identify the caller by API key when present, otherwise by address.

        Keying on the token means one client cannot evade the limit by changing
        source address, and several clients behind one NAT are not throttled as
        a group.
        """
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            import hashlib

            token = authorization[7:].strip()
            # Hash it: the caller id reaches log records.
            return "key:" + hashlib.sha256(token.encode()).hexdigest()[:16]
        client = request.client
        return f"ip:{client.host}" if client else "ip:unknown"

    def _prune(self, now: float) -> None:
        """Drop idle callers so the dict cannot grow without bound."""
        if len(self._hits) < 10_000:
            return
        stale = [
            caller
            for caller, window in self._hits.items()
            if not window or now - window[-1] > 120.0
        ]
        for caller in stale:
            del self._hits[caller]
