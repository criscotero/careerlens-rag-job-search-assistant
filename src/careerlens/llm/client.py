"""The provider-agnostic LLM boundary.

Everything above this module speaks `LLMRequest` / `LLMResponse` and never
imports a vendor SDK. Everything below (`infrastructure/providers/*`) translates
those types to and from one vendor's wire format.

The point is not to support a hypothetical fifth provider. It is that timeouts,
retries, token accounting, cost attribution, prompt versioning, caching and
tracing are cross-cutting concerns that must be implemented exactly once. A
`ChatOpenAI(...)` constructed at a call site cannot participate in any of them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    """One turn in a conversation sent to a model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    content: str = ""
    #: Populated on assistant turns that requested tools.
    tool_calls: tuple[ToolCall, ...] = ()
    #: Set on TOOL turns to bind the result back to its request.
    tool_call_id: str | None = None
    name: str | None = None

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(
        cls, content: str = "", tool_calls: Sequence[ToolCall] = ()
    ) -> Message:
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tuple(tool_calls))

    @classmethod
    def tool_result(cls, *, tool_call_id: str, name: str, content: str) -> Message:
        return cls(
            role=Role.TOOL,
            content=content,
            tool_call_id=tool_call_id,
            name=name,
        )


class ToolCall(BaseModel):
    """A tool invocation requested by the model.

    `arguments` is deliberately typed as a raw mapping: it is *unvalidated model
    output* at this point. `agents/tools` validates it against the tool's schema
    before anything is executed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    """A tool as advertised to the model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    #: JSON Schema for the arguments object.
    parameters: dict[str, Any]


class ResponseFormat(BaseModel):
    """Request a schema-constrained response.

    Providers that support native structured output enforce this server-side;
    for the rest, `structured_output.py` falls back to prompted JSON plus
    validation. Either way the caller gets a validated model or an exception --
    never a string it has to parse.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool = True


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    UNKNOWN = "unknown"


class Usage(BaseModel):
    """Token accounting for one call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int = 0
    output_tokens: int = 0
    #: Provider-reported cached prompt tokens, when available.
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
        )


class LLMRequest(BaseModel):
    """Everything needed to make one model call, and nothing else.

    Being a plain value object means a request can be hashed for caching,
    serialised into a trace, replayed in a test, or diffed between prompt
    versions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: tuple[Message, ...]
    #: Logical role ("extract", "answer", "draft", "judge"). Routing turns this
    #: into a concrete model; call sites never name models.
    role: str = "answer"
    model: str | None = None
    temperature: float = 0.0
    max_output_tokens: int | None = None
    timeout_s: float | None = None
    stop: tuple[str, ...] = ()

    tools: tuple[ToolSpec, ...] = ()
    #: "auto" | "none" | "required" | a specific tool name.
    tool_choice: str = "auto"
    response_format: ResponseFormat | None = None

    #: Version of the prompt that produced `messages`, recorded on the response
    #: so an evaluation run can be attributed to an exact prompt revision.
    prompt_version: str | None = None
    prompt_name: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    def cache_key(self) -> str:
        """Stable digest of the semantically significant fields.

        Excludes metadata and prompt bookkeeping: two requests that differ only
        in their trace ids must share a cache entry.
        """
        payload = {
            "messages": [
                {
                    "role": str(m.role),
                    "content": m.content,
                    "tool_calls": [
                        {"name": tc.name, "arguments": tc.arguments}
                        for tc in m.tool_calls
                    ],
                    "tool_call_id": m.tool_call_id,
                }
                for m in self.messages
            ],
            "model": self.model,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "stop": list(self.stop),
            "tools": [t.model_dump() for t in self.tools],
            "tool_choice": self.tool_choice,
            "response_format": (
                self.response_format.model_dump(by_alias=True)
                if self.response_format
                else None
            ),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def is_deterministic(self) -> bool:
        """Only temperature-0 requests are safe to cache."""
        return self.temperature == 0.0


class LLMResponse(BaseModel):
    """The result of one model call, with everything needed to account for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: FinishReason = FinishReason.UNKNOWN

    provider: str = ""
    model: str = ""
    role: str = ""

    usage: Usage = Field(default_factory=Usage)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 1
    cached: bool = False

    request_id: str | None = None
    prompt_version: str | None = None
    prompt_name: str | None = None
    raw_finish_reason: str | None = None

    @property
    def truncated(self) -> bool:
        """True when the model stopped because it ran out of output budget.

        Worth checking explicitly: a truncated JSON body is the single most
        common cause of structured-output failures.
        """
        return self.finish_reason is FinishReason.LENGTH

    def as_log_fields(self) -> dict[str, Any]:
        """Metrics-shaped view. Contains no prompt or completion text."""
        return {
            "provider": self.provider,
            "model": self.model,
            "llm_role": self.role,
            "prompt_name": self.prompt_name,
            "prompt_version": self.prompt_version,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 2),
            "attempts": self.attempts,
            "cached": self.cached,
            "finish_reason": str(self.finish_reason),
        }


@runtime_checkable
class LLMClient(Protocol):
    """The interface the application depends on.

    Async because every implementation is network-bound. The fake provider is
    async too, so tests exercise the same code path as production.
    """

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute one model call.

        Implementations must raise a `careerlens.exceptions.LLMError` subclass
        on failure rather than leaking a vendor exception.
        """
        ...

    async def aclose(self) -> None:
        """Release any underlying connection pool."""
        ...


@runtime_checkable
class Provider(Protocol):
    """A single vendor adapter, wrapped by `RoutedLLMClient`.

    Providers implement the wire translation only: no retries, no caching, no
    metrics. Those live in one place above them.
    """

    name: str

    async def complete(
        self, request: LLMRequest, *, model: str, timeout_s: float
    ) -> LLMResponse: ...

    async def aclose(self) -> None: ...


# Resolve the forward reference from Message.tool_calls.
Message.model_rebuild()
