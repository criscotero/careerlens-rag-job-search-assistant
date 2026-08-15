"""Exception handling at the HTTP boundary.

One rule: an internal exception never reaches a client verbatim. Every
`CareerLensError` already carries an `error_code` and an `http_status`, so the
mapping is mechanical; anything else becomes a generic 500 with the request id,
and the detail goes to the logs.

The `context` on a `CareerLensError` is filtered before it is returned. Contexts
routinely carry filesystem paths, provider error text, and prompt fragments --
useful in a log, not something to hand an unauthenticated caller.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from careerlens.exceptions import CareerLensError
from careerlens.observability import get_logger

log = get_logger(__name__)

#: Context keys safe to return: limits and identifiers the caller already knows
#: or needs in order to correct their request.
_SAFE_CONTEXT_KEYS = frozenset(
    {
        "limit",
        "limit_type",
        "max_bytes",
        "max_chars",
        "max_pages",
        "max_attempts",
        "length",
        "pages",
        "retry_after_seconds",
        "field",
        "violations",
        "job_id",
        "reason",
        "timeout_s",
        "size_bytes",
        "hint",
    }
)


def _safe_details(context: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in context.items() if key in _SAFE_CONTEXT_KEYS}


def register_exception_handlers(app: FastAPI) -> None:
    """Install handlers for every failure shape the API can produce."""

    @app.exception_handler(CareerLensError)
    async def _careerlens_error(request: Request, exc: CareerLensError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", "")
        # 5xx is our problem and warrants a stack trace; 4xx is the caller's.
        if exc.http_status >= 500:
            log.exception(
                "api.error", error_code=exc.error_code, **_safe_details(exc.context)
            )
        else:
            log.info(
                "api.client_error",
                error_code=exc.error_code,
                **_safe_details(exc.context),
            )

        return JSONResponse(
            status_code=exc.http_status,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "request_id": request_id,
                "details": _safe_details(exc.context),
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Flatten pydantic errors into the standard error shape."""
        violations = [
            {
                "field": ".".join(str(p) for p in error["loc"][1:]) or "body",
                "message": error["msg"],
            }
            for error in exc.errors()[:10]
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error_code": "validation_error",
                "message": "The request body failed validation",
                "request_id": getattr(request.state, "request_id", ""),
                "details": {"violations": violations},
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        """Normalise HTTPException, including the dict details routes raise."""
        # Routes raise HTTPException with either a plain string (Starlette's
        # own 404s and 405s) or a dict carrying our error shape.
        detail: Any = exc.detail
        details: dict[str, Any] = {}
        if isinstance(detail, dict):
            error_code = str(detail.get("error_code", "http_error"))
            message = str(detail.get("message", "Request failed"))
            raw_details = detail.get("details", {})
            if isinstance(raw_details, dict):
                details = raw_details
        else:
            error_code = _CODE_BY_STATUS.get(exc.status_code, "http_error")
            message = str(detail)

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": error_code,
                "message": message,
                "request_id": getattr(request.state, "request_id", ""),
                "details": details,
            },
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        """The backstop. Nothing about the exception reaches the client."""
        request_id = getattr(request.state, "request_id", "")
        log.exception("api.unhandled_exception", error_type=type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "internal_error",
                "message": (
                    "An unexpected error occurred. Quote the request_id when "
                    "reporting this."
                ),
                "request_id": request_id,
                "details": {},
            },
        )


_CODE_BY_STATUS: dict[int, str] = {
    400: "bad_request",
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "request_too_large",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
    504: "gateway_timeout",
}
