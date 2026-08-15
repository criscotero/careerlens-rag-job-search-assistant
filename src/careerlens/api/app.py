"""FastAPI application factory.

A factory rather than a module-level `app = FastAPI()` so that tests can build
an isolated instance with injected settings and a fake provider, without
patching imports or sharing state between test cases.

Middleware order is significant and runs outermost-first:

    RequestContext   assign the request id before anything can log
    CORS             answer preflight before doing work
    BodySizeLimit    reject oversized bodies before rate limiting counts them
    RateLimit        throttle the requests that get this far
    -> routes
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from careerlens import __version__
from careerlens.api.dependencies import AppContainer
from careerlens.api.errors import register_exception_handlers
from careerlens.api.middleware import (
    BodySizeLimitMiddleware,
    RateLimitMiddleware,
    RequestContextMiddleware,
)
from careerlens.api.routes import admin, health, letters, profile, search
from careerlens.config import Settings, get_settings
from careerlens.observability import configure_logging, get_logger

log = get_logger(__name__)

DESCRIPTION = """
Grounded job-search assistant.

Submit a resume, get a structured profile, search an indexed corpus of job
postings, and receive answers whose every recommendation is verified against
what was actually retrieved.

**What makes the answers trustworthy**

* Retrieval is hybrid (dense + BM25) and consolidates chunks into postings.
* The generator returns a schema, not prose, with a `job_id` per recommendation.
* Every cited `job_id` is checked against the retrieved set before the answer is
  returned. `grounded: false` means a guardrail fired and the answer was
  withheld.
* Cover-letter claims are verified against the candidate's own profile.

**Operational endpoints**: `/health`, `/ready`, `/metrics`, `/v1/admin/*`.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application."""
    resolved = settings or get_settings()

    configure_logging(
        level=resolved.observability.log_level,
        fmt=resolved.observability.log_format,
        force=True,
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build the object graph at boot and release it on shutdown.

        Building eagerly means a bad credential or an unreadable prompt fails
        the process at start-up rather than on a user's first request.
        """
        log.info(
            "startup.begin",
            version=__version__,
            environment=resolved.environment,
            provider=resolved.llm.provider,
        )
        # An already-injected container wins. This is the seam that lets tests
        # and the evaluation harness supply a graph built from fakes without
        # patching imports -- and it means the app they exercise is the real
        # one, middleware, routing, error handlers and all.
        container = getattr(app.state, "container", None)
        if container is None:
            container = AppContainer.build(resolved)
            app.state.container = container
        else:
            log.info("startup.using_injected_container")
        log.info("startup.complete", index_ready=container.index_ready)
        try:
            yield
        finally:
            # Closes the provider connection pool. Uvicorn waits for in-flight
            # requests before running this, which is what makes shutdown
            # graceful rather than abrupt.
            log.info("shutdown.begin")
            await container.aclose()
            log.info("shutdown.complete")

    app = FastAPI(
        title="CareerLens",
        description=DESCRIPTION,
        version=__version__,
        lifespan=lifespan,
        root_path=resolved.api.root_path,
        # Interactive docs are genuinely useful for a portfolio API and expose
        # nothing that /openapi.json does not.
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
    )

    register_exception_handlers(app)

    # Added in reverse: Starlette applies the last-added middleware outermost.
    app.add_middleware(
        RateLimitMiddleware,
        per_minute=resolved.api.rate_limit_per_minute,
        burst=resolved.api.rate_limit_burst,
    )
    app.add_middleware(
        BodySizeLimitMiddleware, max_bytes=resolved.api.max_request_bytes
    )
    if resolved.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved.api.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            max_age=600,
        )
    app.add_middleware(RequestContextMiddleware)

    app.include_router(health.router)
    app.include_router(search.router)
    app.include_router(profile.router)
    app.include_router(letters.router)
    app.include_router(admin.router)

    return app


_default: FastAPI | None = None


def __getattr__(name: str) -> FastAPI:
    """Provide `careerlens.api.app:app` without building it at import time.

    Uvicorn and the Dockerfile address the app by that path, which normally
    means a module-level `app = create_app()`. That has a side effect: importing
    *anything* from this package would then construct a FastAPI instance and
    reconfigure global logging -- which it did, silently overriding the CLI's
    own log level. PEP 562 module-level `__getattr__` keeps the import path
    working while deferring construction to first access.
    """
    if name != "app":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    global _default  # noqa: PLW0603 - lazy module singleton
    if _default is None:
        _default = create_app()
    return _default
