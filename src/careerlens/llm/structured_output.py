"""Schema-constrained generation.

`generate_structured()` is the only way the application obtains structured data
from a model. It returns a validated Pydantic instance or raises; it never
returns a string for the caller to parse.

Three layers of defence, cheapest first:

1. **Provider-enforced schema.** The JSON Schema derived from the Pydantic model
   is sent as a `response_format`, so a conforming provider cannot emit
   non-conforming JSON at all.
2. **Tolerant extraction.** Even so, models wrap JSON in prose or code fences.
   `extract_json_object` recovers the object by brace matching rather than by
   regex, which survives nested braces and strings containing braces.
3. **One bounded repair round trip.** On a validation failure the model is shown
   its own output and the specific validation errors and asked to correct it.
   Exactly one repair: a second failure means the schema or the prompt is wrong,
   and looping would just spend money confirming that.

`StructuredOutputError` carries the raw text and the validation errors, so a
failure is diagnosable from logs without re-running the request.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from careerlens.exceptions import StructuredOutputError
from careerlens.llm.client import (
    LLMRequest,
    LLMResponse,
    Message,
    ResponseFormat,
)
from careerlens.llm.reliability import RequestBudget
from careerlens.observability import get_logger

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------- #
# JSON Schema derivation
# --------------------------------------------------------------------------- #
def build_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Derive a strict JSON Schema from a Pydantic model.

    Providers that offer strict structured output impose a restricted subset of
    JSON Schema: every property must be listed in `required`, and
    `additionalProperties` must be false at every level. Pydantic marks fields
    with defaults as optional, so we promote all of them to required and express
    optionality through nullable types instead -- which is also better for the
    model, since an explicitly-null field is unambiguous where an absent one is
    not.
    """
    schema = model.model_json_schema()
    strict: dict[str, Any] = _strictify(_inline_refs(schema, schema.get("$defs", {})))
    return strict


def _inline_refs(node: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    """Resolve `$ref` pointers into the tree.

    Providers vary in `$ref`/`$defs` support; inlining sidesteps the question
    entirely. The depth cap guards against a self-referential schema, which none
    of ours are but which would otherwise recurse forever.
    """
    if depth > 12:
        return node
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target = defs.get(ref.removeprefix("#/$defs/"), {})
            merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
            return _inline_refs(merged, defs, depth + 1)
        return {
            key: _inline_refs(value, defs, depth + 1)
            for key, value in node.items()
            if key != "$defs"
        }
    if isinstance(node, list):
        return [_inline_refs(item, defs, depth + 1) for item in node]
    return node


def _strictify(node: Any) -> Any:
    """Make every object closed and every property required."""
    if isinstance(node, dict):
        result = {key: _strictify(value) for key, value in node.items()}
        if result.get("type") == "object" and "properties" in result:
            result["additionalProperties"] = False
            result["required"] = list(result["properties"].keys())
        return result
    if isinstance(node, list):
        return [_strictify(item) for item in node]
    return node


# --------------------------------------------------------------------------- #
# JSON extraction
# --------------------------------------------------------------------------- #
def extract_json_object(text: str) -> str | None:
    """Pull the first complete JSON object out of a response.

    Brace matching with string/escape awareness rather than a regex, because a
    posting title containing `{` inside a JSON string value is enough to defeat
    the naive `\\{.*\\}` approach.
    """
    if not text:
        return None

    stripped = text.strip()
    # Fenced blocks: ```json ... ``` or ``` ... ```
    if stripped.startswith("```"):
        without_open = stripped.split("\n", 1)[-1]
        end = without_open.rfind("```")
        stripped = (without_open[:end] if end != -1 else without_open).strip()

    start = stripped.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(stripped)):
        char = stripped[index]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return stripped[start : index + 1]
    return None


def parse_into(model: type[T], text: str) -> T:
    """Validate raw model output against `model`, or raise StructuredOutputError."""
    payload = extract_json_object(text)
    if payload is None:
        raise StructuredOutputError(
            "Model response contained no JSON object",
            schema=model.__name__,
            raw_preview=text[:400],
        )
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(
            "Model response was not valid JSON",
            schema=model.__name__,
            json_error=str(exc),
            raw_preview=payload[:400],
        ) from exc

    if not isinstance(data, dict):
        raise StructuredOutputError(
            "Model returned a JSON value that is not an object",
            schema=model.__name__,
            json_type=type(data).__name__,
        )

    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise StructuredOutputError(
            "Model output did not satisfy the schema",
            schema=model.__name__,
            violations=_summarise_errors(exc),
            raw_preview=payload[:400],
        ) from exc


def _summarise_errors(error: ValidationError, limit: int = 8) -> list[str]:
    """Compact, loggable rendering of pydantic errors."""
    summary: list[str] = []
    for item in error.errors()[:limit]:
        location = ".".join(str(part) for part in item["loc"]) or "<root>"
        summary.append(f"{location}: {item['msg']}")
    return summary


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
_REPAIR_INSTRUCTION = (
    "Your previous response did not satisfy the required JSON schema.\n\n"
    "Validation errors:\n{errors}\n\n"
    "Return the corrected JSON object only. No prose, no code fences. "
    "Preserve the content you already produced wherever it was valid; change "
    "only what the errors identify."
)


async def generate_structured(
    client: Any,
    request: LLMRequest,
    schema: type[T],
    *,
    budget: RequestBudget | None = None,
    allow_repair: bool = True,
) -> tuple[T, LLMResponse]:
    """Generate and validate a structured response.

    Returns the validated instance alongside the `LLMResponse` so the caller can
    still account for tokens, cost and latency. When a repair round trip
    happened, the returned response is the repaired one and its usage covers
    only that call -- the budget has been charged for both.
    """
    constrained = request.model_copy(
        update={
            "response_format": ResponseFormat(
                name=schema.__name__,
                schema=build_json_schema(schema),
            )
        }
    )

    response = await client.generate(constrained, budget=budget)

    try:
        return parse_into(schema, response.text), response
    except StructuredOutputError as first_error:
        if not allow_repair:
            raise
        # A truncated response is not a schema problem -- retrying identically
        # will truncate again. Surface it as itself.
        if response.truncated:
            raise StructuredOutputError(
                "Model output was truncated before the JSON object was closed",
                schema=schema.__name__,
                max_output_tokens=constrained.max_output_tokens,
            ) from first_error

        log.warning(
            "structured_output.repair",
            schema=schema.__name__,
            prompt_name=request.prompt_name,
            violations=first_error.context.get("violations"),
        )

        errors = first_error.context.get("violations") or [first_error.message]
        repair_request = constrained.model_copy(
            update={
                "messages": (
                    *constrained.messages,
                    Message.assistant(response.text),
                    Message.user(
                        _REPAIR_INSTRUCTION.format(
                            errors="\n".join(f"- {e}" for e in errors)
                        )
                    ),
                )
            }
        )
        repaired = await client.generate(repair_request, budget=budget)
        try:
            return parse_into(schema, repaired.text), repaired
        except StructuredOutputError as second_error:
            # Chain both failures: the first is usually the informative one.
            raise StructuredOutputError(
                "Model output failed schema validation after one repair attempt",
                schema=schema.__name__,
                first_violations=first_error.context.get("violations"),
                second_violations=second_error.context.get("violations"),
            ) from second_error
