"""OpenAI adapter.

The only module in the application that imports the OpenAI SDK. Its whole job is
translation: `LLMRequest` -> wire format, wire response -> `LLMResponse`, and
vendor exception -> `careerlens.exceptions`. No retries, no caching, no metrics
-- `llm/routing.py` owns those, once, for every provider.

Error translation matters more than it looks. The SDK raises a dozen exception
types with different semantics, and the retry policy needs to know which of them
are worth a second attempt. Getting this mapping wrong means either retrying a
malformed request three times or giving up on a transient 503.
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
    Message,
    Role,
    ToolCall,
    Usage,
)
from careerlens.observability import get_logger

log = get_logger(__name__)

_FINISH_REASONS: dict[str, FinishReason] = {
    "stop": FinishReason.STOP,
    "length": FinishReason.LENGTH,
    "tool_calls": FinishReason.TOOL_CALLS,
    "function_call": FinishReason.TOOL_CALLS,
    "content_filter": FinishReason.CONTENT_FILTER,
}


class OpenAIProvider:
    """Chat Completions adapter."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None = None,
        max_connections: int = 20,
    ) -> None:
        # Imported lazily so that `import careerlens` does not require the SDK
        # to be installed for, say, the retrieval evaluation.
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            # Retries and timeouts are enforced by routing.py against the whole
            # attempt. Letting the SDK retry too would multiply the two limits
            # and make the effective timeout unknowable.
            max_retries=0,
            timeout=None,
        )
        self._max_connections = max_connections

    # ------------------------------------------------------------------ #
    async def complete(
        self, request: LLMRequest, *, model: str, timeout_s: float
    ) -> LLMResponse:
        payload = self._build_payload(request, model=model)
        try:
            completion = await self._client.chat.completions.create(
                **payload, timeout=timeout_s
            )
        except Exception as exc:
            raise self._translate(exc) from exc

        return self._parse(completion)

    # ------------------------------------------------------------------ #
    def _build_payload(self, request: LLMRequest, *, model: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [self._encode_message(m) for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_output_tokens:
            payload["max_completion_tokens"] = request.max_output_tokens
        if request.stop:
            payload["stop"] = list(request.stop)

        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]
            if request.tool_choice in {"auto", "none", "required"}:
                payload["tool_choice"] = request.tool_choice
            else:
                payload["tool_choice"] = {
                    "type": "function",
                    "function": {"name": request.tool_choice},
                }

        if request.response_format is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.response_format.name,
                    "schema": request.response_format.schema_,
                    "strict": request.response_format.strict,
                },
            }
        return payload

    @staticmethod
    def _encode_message(message: Message) -> dict[str, Any]:
        if message.role is Role.TOOL:
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content,
            }

        encoded: dict[str, Any] = {"role": str(message.role)}
        # An assistant turn that only requested tools has no content, and the
        # API rejects an empty string there.
        if message.content or not message.tool_calls:
            encoded["content"] = message.content
        if message.tool_calls:
            import json

            encoded["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
        return encoded

    @staticmethod
    def _parse(completion: Any) -> LLMResponse:
        import json

        if not completion.choices:
            raise LLMError("Provider returned no choices")

        choice = completion.choices[0]
        message = choice.message

        tool_calls: list[ToolCall] = []
        for raw in getattr(message, "tool_calls", None) or []:
            try:
                arguments = json.loads(raw.function.arguments or "{}")
            except json.JSONDecodeError:
                # Malformed tool arguments are a model failure, not a transport
                # one. Keep the call with empty arguments so the tool layer
                # rejects it with a specific, actionable error.
                log.warning(
                    "openai.tool_arguments_unparseable",
                    tool=raw.function.name,
                )
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            tool_calls.append(
                ToolCall(id=raw.id, name=raw.function.name, arguments=arguments)
            )

        raw_finish = choice.finish_reason or ""
        finish = _FINISH_REASONS.get(raw_finish, FinishReason.UNKNOWN)
        # Normalised identically to the Gemini adapter: if the model asked for
        # tools, that is what it did, whatever the provider labelled it.
        if tool_calls:
            finish = FinishReason.TOOL_CALLS

        usage = completion.usage
        cached = 0
        if usage is not None:
            details = getattr(usage, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0

        return LLMResponse(
            text=message.content or "",
            tool_calls=tuple(tool_calls),
            finish_reason=finish,
            raw_finish_reason=raw_finish,
            request_id=getattr(completion, "id", None),
            usage=Usage(
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                cached_input_tokens=cached,
            ),
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _translate(exc: Exception) -> LLMError:
        """Map an SDK exception onto our hierarchy, preserving retryability."""
        import openai

        detail = str(exc)[:300]

        if isinstance(exc, openai.APITimeoutError):
            return LLMTimeoutError("OpenAI request timed out", detail=detail)
        if isinstance(exc, openai.RateLimitError):
            return LLMRateLimitError("OpenAI rate limit reached", detail=detail)
        if isinstance(exc, openai.APIConnectionError):
            # Network-level failure: transient by nature, so retryable.
            return LLMServerError("Could not reach OpenAI", detail=detail)
        if isinstance(exc, openai.InternalServerError):
            return LLMServerError("OpenAI returned a server error", detail=detail)
        if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
            # Not retryable: the key will still be wrong in 500 ms.
            return LLMBadRequestError("OpenAI rejected the credentials", detail=detail)
        if isinstance(exc, openai.BadRequestError):
            lowered = detail.lower()
            if "context length" in lowered or "maximum context" in lowered:
                return LLMContextLengthError(
                    "Prompt exceeded the context window", detail=detail
                )
            if "content_filter" in lowered or "content policy" in lowered:
                return LLMContentFilterError(
                    "OpenAI refused the request", detail=detail
                )
            return LLMBadRequestError("OpenAI rejected the request", detail=detail)
        if isinstance(exc, openai.APIStatusError):
            status = getattr(exc, "status_code", 0)
            if status >= 500:
                return LLMServerError(
                    "OpenAI server error", status=status, detail=detail
                )
            return LLMBadRequestError("OpenAI error", status=status, detail=detail)

        return LLMError("Unexpected OpenAI failure", detail=detail)

    async def aclose(self) -> None:
        await self._client.close()
