"""Tool definitions.

A tool is treated as a real API with an untrusted caller, because that is
exactly what it is: the arguments come from a language model, and a model can be
steered by content in the documents it just read.

Every tool therefore declares:

* a **name** the model sees;
* a **description** that is the tool's actual documentation to the model;
* an **input schema** as a Pydantic model, validated before execution;
* an **output type**, rendered deterministically for the model to read;
* **permissions**, checked against the caller's context rather than asserted by
  the model;
* the **failures** it can produce, each mapped onto a `ToolError` subclass.

The single most important line in this file is in `Tool.invoke`: arguments are
validated against the schema *before* the handler runs. "The model produced it"
is not a reason to trust a value.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from careerlens.exceptions import (
    ToolExecutionError,
    ToolInputError,
)
from careerlens.llm.client import ToolSpec
from careerlens.llm.structured_output import build_json_schema
from careerlens.observability import get_logger, record_tool_call, span

log = get_logger(__name__)

TInput = TypeVar("TInput", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Who is calling, and what they are allowed to do.

    Authorisation lives here, in code, and is never delegated to the model. A
    tool checks `permissions`; it does not ask the model whether the user is
    allowed to do something.
    """

    request_id: str
    session_id: str | None = None
    permissions: frozenset[str] = frozenset()
    #: Job ids surfaced to this conversation so far. `draft_cover_letter` will
    #: only write about a posting the user has actually been shown -- otherwise
    #: an injected instruction could make the agent draft a letter for an
    #: arbitrary id it named itself.
    visible_job_ids: frozenset[str] = frozenset()
    extras: dict[str, Any] = field(default_factory=dict)

    def allows(self, permission: str) -> bool:
        return permission in self.permissions


@dataclass(frozen=True, slots=True)
class ToolResult:
    """What a tool returns to the loop."""

    #: Rendered for the model to read.
    content: str
    #: Structured payload for the application; never shown to the model.
    data: Any = None
    ok: bool = True
    error_code: str | None = None
    latency_ms: float = 0.0

    @classmethod
    def failure(cls, message: str, *, error_code: str) -> ToolResult:
        return cls(content=message, ok=False, error_code=error_code)


class Tool(ABC, Generic[TInput]):
    """Base class for every tool the agent can call."""

    name: str
    description: str
    input_model: type[TInput]
    #: Permission the caller must hold. Empty means no permission required.
    required_permission: str = ""

    # ------------------------------------------------------------------ #
    def spec(self) -> ToolSpec:
        """The advertisement sent to the model."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=build_json_schema(self.input_model),
        )

    def validate_arguments(self, arguments: dict[str, Any]) -> TInput:
        """Validate model-produced arguments.

        Raises `ToolInputError` with the specific violations, which the loop
        feeds back to the model so it can correct itself -- a far better outcome
        than a generic failure the model cannot act on.
        """
        if not isinstance(arguments, dict):
            raise ToolInputError(
                "Tool arguments must be a JSON object",
                tool=self.name,
                got=type(arguments).__name__,
            )
        try:
            return self.input_model.model_validate(arguments)
        except ValidationError as exc:
            violations = [
                f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()[:6]
            ]
            raise ToolInputError(
                "Tool arguments failed validation",
                tool=self.name,
                violations=violations,
            ) from exc

    async def invoke(
        self, arguments: dict[str, Any], context: ToolContext
    ) -> ToolResult:
        """Validate, authorise, execute, and record."""
        started = time.perf_counter()

        with span("tool.invoke", tool=self.name):
            try:
                validated = self.validate_arguments(arguments)

                if self.required_permission and not context.allows(
                    self.required_permission
                ):
                    # Authorisation is deterministic and happens before any work.
                    raise ToolExecutionError(
                        "Caller is not permitted to use this tool",
                        tool=self.name,
                        required_permission=self.required_permission,
                    )

                result = await self.run(validated, context)

            except ToolInputError:
                record_tool_call(
                    tool=self.name,
                    outcome="invalid_input",
                    latency_s=time.perf_counter() - started,
                )
                raise
            except ToolExecutionError:
                record_tool_call(
                    tool=self.name,
                    outcome="error",
                    latency_s=time.perf_counter() - started,
                )
                raise
            except Exception as exc:
                record_tool_call(
                    tool=self.name,
                    outcome="error",
                    latency_s=time.perf_counter() - started,
                )
                # Never let a tool's internal exception type escape into the
                # agent loop, where it would be indistinguishable from a bug.
                raise ToolExecutionError(
                    "Tool raised an unexpected error",
                    tool=self.name,
                    error_type=type(exc).__name__,
                ) from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        record_tool_call(
            tool=self.name,
            outcome="ok" if result.ok else "failed",
            latency_s=latency_ms / 1000.0,
        )
        log.info(
            "tool.completed",
            tool=self.name,
            ok=result.ok,
            latency_ms=round(latency_ms, 2),
        )
        return ToolResult(
            content=result.content,
            data=result.data,
            ok=result.ok,
            error_code=result.error_code,
            latency_ms=latency_ms,
        )

    @abstractmethod
    async def run(self, arguments: TInput, context: ToolContext) -> ToolResult:
        """Execute with validated arguments. Implemented by each tool."""
        raise NotImplementedError


class ToolRegistry:
    """The tools available to a loop, and the allowlist that bounds them."""

    def __init__(
        self, tools: list[Tool[Any]], *, allowed: list[str] | None = None
    ) -> None:
        self._tools = {tool.name: tool for tool in tools}
        # An allowlist of None means "everything registered". An explicit list
        # is what config uses, so enabling a tool is a deliberate act.
        self._allowed = set(allowed) if allowed is not None else set(self._tools)

    def get(self, name: str) -> Tool[Any] | None:
        if name not in self._allowed:
            return None
        return self._tools.get(name)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(
            tool.spec()
            for name, tool in sorted(self._tools.items())
            if name in self._allowed
        )

    def names(self) -> list[str]:
        return sorted(name for name in self._tools if name in self._allowed)

    def __len__(self) -> int:
        return len(self.names())
