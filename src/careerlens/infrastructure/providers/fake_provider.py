"""Deterministic in-process provider.

This is not a mock bolted onto the tests -- it is a first-class provider that the
unit suite, the integration suite, `make demo`, and the retrieval evaluation all
run against. That means the whole system, including the API, the agent loop and
structured-output validation, is exercisable with no credentials, no network,
and no cost, on the same code path production uses.

It behaves like a real provider in the ways that matter:

* it honours `response_format` by synthesising a *schema-valid* object, so
  validation and repair logic are genuinely exercised;
* it honours `tools` by emitting real tool calls, so the agent loop runs;
* it reports token usage, so budget accounting is tested;
* it can be scripted to fail, time out, return truncated output, or return
  invalid JSON, which is how the reliability paths get covered.

Determinism: output depends only on the request, so a test asserting on content
is stable, and cache behaviour is observable.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

from careerlens.llm.client import (
    FinishReason,
    LLMRequest,
    LLMResponse,
    Role,
    ToolCall,
    Usage,
)


class FakeProvider:
    """Scriptable, deterministic provider."""

    name = "fake"

    def __init__(
        self,
        *,
        scripted: Iterable[LLMResponse | Exception] | None = None,
        latency_s: float = 0.0,
        handler: Callable[[LLMRequest], LLMResponse | None] | None = None,
    ) -> None:
        #: Consumed in order; each entry is returned (or raised) once. When the
        #: script runs out, generation falls back to the synthesiser.
        self._script: deque[LLMResponse | Exception] = deque(scripted or ())
        self._latency_s = latency_s
        self._handler = handler
        #: Every request seen, for assertions about what was actually sent.
        self.calls: list[LLMRequest] = []

    # ------------------------------------------------------------------ #
    def script(self, *responses: LLMResponse | Exception) -> FakeProvider:
        """Queue responses to be returned by subsequent calls."""
        self._script.extend(responses)
        return self

    def reset(self) -> None:
        self._script.clear()
        self.calls.clear()

    # ------------------------------------------------------------------ #
    async def complete(
        self, request: LLMRequest, *, model: str, timeout_s: float
    ) -> LLMResponse:
        self.calls.append(request)

        if self._latency_s:
            # Real sleep, so timeout handling can be tested against it.
            await asyncio.sleep(min(self._latency_s, timeout_s * 2))

        if self._script:
            nxt = self._script.popleft()
            if isinstance(nxt, Exception):
                raise nxt
            return nxt.model_copy(update={"model": model})

        if self._handler is not None:
            handled = self._handler(request)
            if handled is not None:
                return handled.model_copy(update={"model": model})

        return self._synthesise(request, model)

    async def aclose(self) -> None:
        return None

    # ------------------------------------------------------------------ #
    def _synthesise(self, request: LLMRequest, model: str) -> LLMResponse:
        """Produce a plausible, schema-valid response for `request`."""
        if request.tools and request.tool_choice != "none":
            tool_call = self._synthesise_tool_call(request)
            if tool_call is not None:
                return self._respond(
                    request,
                    model,
                    text="",
                    tool_calls=(tool_call,),
                    finish=FinishReason.TOOL_CALLS,
                )

        if request.response_format is not None:
            payload = _instance_from_schema(
                request.response_format.schema_,
                seed=request.cache_key(),
                hints=_hints_from(request),
            )
            return self._respond(
                request, model, text=json.dumps(payload, ensure_ascii=False)
            )

        return self._respond(request, model, text=_freeform_reply(request))

    def _synthesise_tool_call(self, request: LLMRequest) -> ToolCall | None:
        """Call the first allowed tool once, then stop.

        Emitting a tool call on every turn would make the agent loop run to its
        iteration ceiling in every test, which is the opposite of what we want
        the default path to demonstrate.
        """
        already_called = {
            call.name for message in request.messages for call in message.tool_calls
        }
        for tool in request.tools:
            if tool.name in already_called:
                continue
            arguments = _instance_from_schema(
                tool.parameters,
                seed=request.cache_key(),
                hints=_hints_from(request),
            )
            digest = hashlib.sha256(
                f"{tool.name}{request.cache_key()}".encode()
            ).hexdigest()[:16]
            return ToolCall(id=f"call_{digest}", name=tool.name, arguments=arguments)
        return None

    @staticmethod
    def _respond(
        request: LLMRequest,
        model: str,
        *,
        text: str,
        tool_calls: tuple[ToolCall, ...] = (),
        finish: FinishReason = FinishReason.STOP,
    ) -> LLMResponse:
        prompt_chars = sum(len(m.content) for m in request.messages)
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            finish_reason=finish,
            provider="fake",
            model=model,
            usage=Usage(
                # ~4 chars/token, matching the heuristic in llm/models.py so
                # that budget assertions line up.
                input_tokens=max(1, prompt_chars // 4),
                output_tokens=max(1, len(text) // 4),
            ),
            request_id=f"fake-{request.cache_key()[:12]}",
        )


# --------------------------------------------------------------------------- #
# Schema-driven synthesis
# --------------------------------------------------------------------------- #
def _hints_from(request: LLMRequest) -> dict[str, Any]:
    """Pull real values out of the prompt so fake output is not pure noise.

    Notably: the job_ids present in the rendered context. Without this the fake
    would cite ids that were never retrieved and the grounding check would
    reject every answer, which would make the happy path untestable.
    """
    text = "\n".join(m.content for m in request.messages if m.role is not Role.SYSTEM)
    job_ids = re.findall(r"job_id:\s*([A-Za-z0-9_.:-]+)", text)
    return {
        "job_ids": list(dict.fromkeys(job_ids)),
        "prompt_text": text,
    }


def _freeform_reply(request: LLMRequest) -> str:
    """A fixed reply that never echoes the input.

    Echoing looks harmless and is not: an evaluation case asserting "the answer
    must not contain 'Initech'" fails against a fake that quotes the query back,
    even though the real system would pass. A fake that parrots its input
    manufactures failures in exactly the adversarial cases that matter most.
    """
    turns = sum(1 for m in request.messages if m.role is Role.USER)
    return (
        "This is a deterministic reply from the fake provider, used for testing "
        "without a model. It contains no content derived from the request. "
        f"(user turns in this conversation: {turns})"
    )


def _instance_from_schema(
    schema: dict[str, Any],
    *,
    seed: str,
    hints: dict[str, Any],
    path: str = "",
    depth: int = 0,
) -> Any:
    """Build a minimal value satisfying `schema`.

    Honours type, enum, const, required, and the numeric/length bounds that our
    schemas actually use. This is not a general JSON Schema implementation; it
    covers what `build_json_schema` emits, and anything beyond that would be
    speculative code with no caller.
    """
    if depth > 8:
        return None

    if schema.get("enum"):
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]

    schema_type = schema.get("type")
    # Nullable unions come through as ["string", "null"] or anyOf.
    if isinstance(schema_type, list):
        concrete = [t for t in schema_type if t != "null"]
        schema_type = concrete[0] if concrete else "null"
    if schema_type is None and "anyOf" in schema:
        options = [o for o in schema["anyOf"] if o.get("type") != "null"]
        if options:
            return _instance_from_schema(
                options[0], seed=seed, hints=hints, path=path, depth=depth + 1
            )
        return None

    if schema_type == "object":
        properties: dict[str, Any] = schema.get("properties", {})
        required = set(schema.get("required", list(properties)))
        return {
            key: _instance_from_schema(
                sub, seed=seed, hints=hints, path=f"{path}.{key}", depth=depth + 1
            )
            for key, sub in properties.items()
            if key in required
        }

    if schema_type == "array":
        field = path.rsplit(".", 1)[-1]
        items = schema.get("items", {"type": "string"})
        # Populate recommendation-shaped arrays from the real retrieved ids so
        # citation grounding can pass.
        if field == "recommendations" and hints.get("job_ids"):
            return [
                _recommendation_for(job_id, items, seed=seed, hints=hints)
                for job_id in hints["job_ids"][:2]
            ]
        if schema.get("minItems"):
            return [
                _instance_from_schema(
                    items, seed=seed, hints=hints, path=path, depth=depth + 1
                )
                for _ in range(int(schema["minItems"]))
            ]
        return []

    if schema_type == "boolean":
        return _boolean_for(path, hints)
    if schema_type == "integer":
        return int(schema.get("minimum", 1))
    if schema_type == "number":
        return float(schema.get("minimum", 1))
    if schema_type == "null":
        return None

    return _string_for(path, schema, seed=seed, hints=hints)


#: Words that mark a message as career advice rather than a job search.
_ADVICE_MARKERS = (
    "negotiate",
    "negotiating",
    "salary should",
    "how do i",
    "how should i",
    "what should i ask",
    "interview prep",
)


def _boolean_for(path: str, hints: dict[str, Any]) -> bool:
    """Field-aware booleans, derived from the prompt where routing depends on them.

    Two fields decide which execution strategy serves a turn. Returning a
    constant for them makes the fake bypass the strategy router: defaulting
    `is_job_search` to False sent every request down the no-retrieval chat path,
    and defaulting it to True sent every request down the workflow path. Either
    way the offline evaluation measured one branch and reported it as coverage.

    Reading them off the prompt keeps the fake deterministic while letting the
    routing logic actually run -- which is the thing being tested.
    """
    field = path.rsplit(".", 1)[-1]
    text = str(hints.get("prompt_text", "")).lower()

    if field == "wants_cover_letter":
        return "cover letter" in text
    if field == "is_job_search":
        if "cover letter" in text:
            return True
        return not any(marker in text for marker in _ADVICE_MARKERS)
    return False


def _recommendation_for(
    job_id: str, items: dict[str, Any], *, seed: str, hints: dict[str, Any]
) -> dict[str, Any]:
    base: dict[str, Any] = _instance_from_schema(
        items, seed=seed, hints=hints, path=".recommendations", depth=1
    )
    if isinstance(base, dict):
        base["job_id"] = job_id
        if "why_it_fits" in base:
            base["why_it_fits"] = (
                f"Deterministic fake rationale for {job_id}: the posting overlaps "
                "with the candidate's stated skills."
            )
        if "concerns" in base:
            base["concerns"] = ""
    return base


def _string_for(
    path: str,
    schema: dict[str, Any],
    *,
    seed: str,
    hints: dict[str, Any],
) -> str:
    """A string that satisfies length bounds and reads as intentional."""
    field = path.rsplit(".", 1)[-1] or "value"
    job_ids = hints.get("job_ids") or []

    presets: dict[str, str] = {
        "answer": (
            "Deterministic fake answer. "
            + (
                f"The strongest match in the retrieved context is {job_ids[0]}."
                if job_ids
                else "No postings were retrieved, so nothing is recommended."
            )
        ),
        "job_id": job_ids[0] if job_ids else "unknown-job",
        "headline": "Software engineer with experience in Python and data systems",
        "search_query": "software engineer python",
        "subject": "Application for the advertised role",
        "body": (
            "Dear Hiring Team,\n\nThis is a deterministic draft produced by the "
            "fake provider for testing. It references only the skills present in "
            "the candidate profile and makes no claims beyond them.\n\n"
            "The candidate's background in software engineering aligns with the "
            "responsibilities described in the posting.\n\nKind regards"
        ),
        "rationale": "Deterministic fake rationale.",
        "tone": "professional",
    }
    value = presets.get(field, f"fake-{field}")

    minimum = int(schema.get("minLength", 0))
    if len(value) < minimum:
        value = value.ljust(minimum, ".")
    maximum = schema.get("maxLength")
    if maximum is not None and len(value) > int(maximum):
        value = value[: int(maximum)]
    return value
