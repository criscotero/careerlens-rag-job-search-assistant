"""Liveness, readiness, and metrics.

Deliberately unauthenticated: a probe that needs a credential is a probe that
fails during a credential rotation. None of these return anything sensitive --
readiness returns component status and a chunk count, not configuration.
"""

from __future__ import annotations

from fastapi import APIRouter, Response

from careerlens import __version__
from careerlens.api.dependencies import Container
from careerlens.api.schemas.common import HealthResponse, ReadinessResponse
from careerlens.observability import METRICS_CONTENT_TYPE, render_metrics

router = APIRouter(tags=["operations"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(container: Container) -> HealthResponse:
    """Is the process alive?

    Checks nothing external on purpose. A liveness probe that fails when a
    dependency is down causes the orchestrator to restart a healthy container,
    which never fixes the dependency and turns a partial outage into a full one.
    """
    return HealthResponse(
        status="ok",
        version=__version__,
        environment=container.settings.environment,
    )


@router.get("/ready", response_model=ReadinessResponse, summary="Readiness probe")
async def ready(container: Container, response: Response) -> ReadinessResponse:
    """Can the process serve traffic?

    Returns 503 when a required dependency is unavailable so the load balancer
    stops routing here, while the container keeps running and can recover.
    """
    checks: dict[str, str] = {}

    if container.index_ready and container.index is not None:
        checks["vector_index"] = "ok"
        checks["lexical_index"] = (
            "ok" if container.index.hybrid_available else "degraded: dense-only"
        )
        index_size = container.index.size
    else:
        checks["vector_index"] = container.index_error or "unavailable"
        checks["lexical_index"] = "unavailable"
        index_size = 0

    checks["llm_providers"] = ", ".join(container.client.stats()["providers"])
    checks["prompts"] = "ok"

    is_ready = container.index_ready
    if not is_ready:
        response.status_code = 503

    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        version=__version__,
        checks=checks,
        index_size=index_size,
        ready=is_ready,
    )


@router.get("/metrics", summary="Prometheus metrics", include_in_schema=False)
async def metrics(container: Container) -> Response:
    """Prometheus scrape endpoint.

    Returns 404 when metrics are disabled rather than an empty body, so a
    misconfigured scrape target is visible as a scrape failure.
    """
    if not container.settings.observability.metrics_endpoint_enabled:
        return Response(status_code=404)
    return Response(content=render_metrics(), media_type=METRICS_CONTENT_TYPE)
