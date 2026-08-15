"""Shared response shapes."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    """The single error shape every failing endpoint returns.

    `error_code` is stable and machine-readable; `message` is for humans and may
    change. `request_id` is included so a user reporting a problem can quote
    something that finds the exact trace in the logs.

    Deliberately absent: stack traces, provider error bodies, and internal
    paths. Those go to the logs, not to the client.
    """

    model_config = ConfigDict(extra="forbid")

    error_code: str = Field(description="Stable, machine-readable error identifier.")
    message: str = Field(description="Human-readable explanation.")
    request_id: str = Field(default="", description="Correlates with server logs.")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Safe, non-sensitive context such as limits or field names.",
    )


class UsageInfo(BaseModel):
    """Per-request cost and latency, returned on every generative response.

    Surfacing this to the client is a deliberate choice: it makes the economics
    of the system visible to whoever is integrating with it, rather than a
    surprise on the monthly bill.
    """

    model_config = ConfigDict(extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = Field(
        default=0.0,
        description="Estimated from the configured price table, not billed truth.",
    )
    model_calls: int = 0
    latency_ms: float = 0.0


class HealthResponse(BaseModel):
    """Liveness. Answers only "is this process running?"."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    """Readiness. Answers "can this process serve traffic?".

    Split from liveness because they must drive different actions: a failing
    liveness probe should restart the container, while a failing readiness probe
    should only remove it from the load balancer. Conflating them turns a
    missing index into a restart loop.
    """

    model_config = ConfigDict(extra="forbid")

    status: str
    version: str
    checks: dict[str, str] = Field(
        default_factory=dict,
        description="Per-dependency status: 'ok', 'degraded', or a reason.",
    )
    index_size: int = 0
    ready: bool = True
