"""Google Gemini adapter.

Kept wired and contract-tested so that switching providers is a config change
rather than a code change. It is not the default: the OpenAI path is the one
that has been evaluated, and claiming parity without measuring it would be
exactly the kind of unverified assertion this project tries to avoid.

Requires the `gemini` extra (`uv sync --extra gemini`).
"""

from __future__ import annotations

from typing import Any

from careerlens.exceptions import (
    LLMBadRequestError,
    LLMContentFilterError,
    LLMContextLengthError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from careerlens.llm.client import (
    FinishReason,
    LLMRequest,
    LLMResponse,
    Role,
    ToolCall,
    Usage,
)
from careerlens.observability import get_logger

log = get_logger(__name__)

_FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": FinishReason.STOP,
    "MAX_TOKENS": FinishReason.LENGTH,
    "SAFETY": FinishReason.CONTENT_FILTER,
    "RECITATION": FinishReason.CONTENT_FILTER,
}


class GeminiProvider:
    """google-genai adapter."""

    name = "gemini"

    def __init__(self, *, api_key: str) -> None:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise LLMError(
                "The gemini provider requires the `gemini` extra: "
                "uv sync --extra gemini"
            ) from exc
        self._genai = genai
        self._client = genai.Client(api_key=api_key)

    # ------------------------------------------------------------------ #
    async def complete(
        self, request: LLMRequest, *, model: str, timeout_s: float
    ) -> LLMResponse:
        from google.genai import types

        system_text = "\n\n".join(
            m.content for m in request.messages if m.role is Role.SYSTEM
        )
        contents = self._encode_contents(request, types)

        config: dict[str, Any] = {
            "temperature": request.temperature,
            # milliseconds; routing.py also enforces the timeout with wait_for,
            # so this is defence in depth rather than the primary control.
            "http_options": {"timeout": int(timeout_s * 1000)},
        }
        if system_text:
            config["system_instruction"] = system_text
        if request.max_output_tokens:
            config["max_output_tokens"] = request.max_output_tokens
        if request.stop:
            config["stop_sequences"] = list(request.stop)

        if request.response_format is not None:
            config["response_mime_type"] = "application/json"
            config["response_schema"] = _to_gemini_schema(
                request.response_format.schema_
            )

        if request.tools:
            config["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=tool.name,
                            description=tool.description,
                            parameters=_to_gemini_schema(tool.parameters),
                        )
                        for tool in request.tools
                    ]
                )
            ]

        try:
            response = await self._client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**config),
            )
        except Exception as exc:
            raise self._translate(exc) from exc

        return self._parse(response)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _encode_contents(request: LLMRequest, types: Any) -> list[Any]:
        """Gemini has no system turn and calls the assistant role 'model'."""
        contents: list[Any] = []
        for message in request.messages:
            if message.role is Role.SYSTEM:
                continue
            if message.role is Role.TOOL:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=message.name or "tool",
                                response={"result": message.content},
                            )
                        ],
                    )
                )
                continue

            role = "model" if message.role is Role.ASSISTANT else "user"
            parts: list[Any] = []
            if message.content:
                parts.append(types.Part.from_text(text=message.content))
            for call in message.tool_calls:
                parts.append(
                    types.Part.from_function_call(name=call.name, args=call.arguments)
                )
            if parts:
                contents.append(types.Content(role=role, parts=parts))
        return contents

    @staticmethod
    def _parse(response: Any) -> LLMResponse:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            raise LLMError("Gemini returned no candidates")
        candidate = candidates[0]

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        content = getattr(candidate, "content", None)
        for index, part in enumerate(getattr(content, "parts", None) or []):
            if getattr(part, "text", None):
                text_parts.append(part.text)
            call = getattr(part, "function_call", None)
            if call is not None:
                tool_calls.append(
                    ToolCall(
                        id=getattr(call, "id", None) or f"gemini_call_{index}",
                        name=call.name,
                        arguments=dict(call.args or {}),
                    )
                )

        raw_finish = str(getattr(candidate, "finish_reason", "") or "")
        finish = _FINISH_REASONS.get(
            raw_finish.rsplit(".", maxsplit=1)[-1], FinishReason.UNKNOWN
        )
        # The presence of tool calls is authoritative. Gemini reports STOP
        # alongside function calls, so an "upgrade only from UNKNOWN" rule
        # mislabelled every tool-calling turn as a plain completion.
        if tool_calls:
            finish = FinishReason.TOOL_CALLS

        usage = getattr(response, "usage_metadata", None)
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=tuple(tool_calls),
            finish_reason=finish,
            raw_finish_reason=raw_finish,
            usage=Usage(
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                cached_input_tokens=getattr(usage, "cached_content_token_count", 0)
                or 0,
            ),
            request_id=getattr(response, "response_id", None),
        )

    @staticmethod
    def _translate(exc: Exception) -> LLMError:
        detail = str(exc)[:300]
        lowered = detail.lower()

        if "timeout" in lowered or isinstance(exc, TimeoutError):
            return LLMTimeoutError("Gemini request timed out", detail=detail)

        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if status == 429 or "resource_exhausted" in lowered or "quota" in lowered:
            return LLMRateLimitError("Gemini rate limit reached", detail=detail)
        if isinstance(status, int) and status >= 500:
            return LLMServerError("Gemini server error", status=status, detail=detail)
        if "safety" in lowered or "blocked" in lowered:
            return LLMContentFilterError("Gemini refused the request", detail=detail)
        if "token" in lowered and "exceed" in lowered:
            return LLMContextLengthError(
                "Prompt exceeded the context window", detail=detail
            )
        if isinstance(status, int) and 400 <= status < 500:
            return LLMBadRequestError(
                "Gemini rejected the request", status=status, detail=detail
            )

        return LLMError("Unexpected Gemini failure", detail=detail)

    async def aclose(self) -> None:
        return None


def _to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip JSON Schema keywords Gemini's subset does not accept.

    Gemini rejects unknown keys outright rather than ignoring them, so this is a
    filter rather than a translation.
    """
    unsupported = {"additionalProperties", "$schema", "$defs", "title", "default"}
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in unsupported:
            continue
        if isinstance(value, dict):
            cleaned[key] = _to_gemini_schema(value)
        elif isinstance(value, list):
            cleaned[key] = [
                _to_gemini_schema(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned
