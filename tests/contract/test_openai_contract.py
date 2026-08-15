"""Contract tests for the OpenAI adapter.

These pin the *translation* between our types and the vendor wire format,
without any network call. They are the tests that catch the class of bug you
otherwise only find in production: a request field renamed by an SDK upgrade, an
exception type that stops being retried, a `finish_reason` that stops being
recognised.

The SDK is exercised through a stubbed transport rather than mocked away
entirely, so the payload asserted on is the payload the SDK would actually build.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from careerlens.exceptions import (
    LLMBadRequestError,
    LLMContentFilterError,
    LLMContextLengthError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from careerlens.infrastructure.providers.openai_provider import OpenAIProvider
from careerlens.llm.client import (
    FinishReason,
    LLMRequest,
    Message,
    ResponseFormat,
    ToolCall,
    ToolSpec,
)

pytestmark = pytest.mark.contract


class _Recorder:
    """Captures the payload the adapter builds and returns a canned response."""

    def __init__(self, response: Any) -> None:
        self.response = response
        self.payload: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.payload = kwargs
        return self.response


def _completion(
    *,
    content: str | None = "hello",
    tool_calls: list[Any] | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 12,
    completion_tokens: int = 5,
    cached_tokens: int = 0,
) -> Any:
    """A response shaped exactly like the SDK's."""
    from types import SimpleNamespace

    return SimpleNamespace(
        id="chatcmpl-abc123",
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content, tool_calls=tool_calls),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        ),
    )


@pytest.fixture
def provider() -> OpenAIProvider:
    return OpenAIProvider(api_key="sk-test-not-a-real-key")


def _install(provider: OpenAIProvider, recorder: _Recorder) -> None:
    provider._client.chat.completions.create = recorder.create  # type: ignore[method-assign]


class TestRequestTranslation:
    async def test_messages_and_sampling(self, provider: OpenAIProvider) -> None:
        recorder = _Recorder(_completion())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(Message.system("be helpful"), Message.user("hi")),
                temperature=0.3,
                max_output_tokens=256,
                stop=("STOP",),
            ),
            model="gpt-4o-mini",
            timeout_s=30,
        )

        assert recorder.payload["model"] == "gpt-4o-mini"
        assert recorder.payload["temperature"] == 0.3
        assert recorder.payload["max_completion_tokens"] == 256
        assert recorder.payload["stop"] == ["STOP"]
        assert [m["role"] for m in recorder.payload["messages"]] == ["system", "user"]

    async def test_structured_output_uses_strict_json_schema(
        self, provider: OpenAIProvider
    ) -> None:
        recorder = _Recorder(_completion(content='{"ok": true}'))
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(Message.user("extract"),),
                response_format=ResponseFormat(
                    name="Result",
                    schema={
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                    },
                ),
            ),
            model="gpt-4o-mini",
            timeout_s=30,
        )

        response_format = recorder.payload["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "Result"
        assert response_format["json_schema"]["strict"] is True

    async def test_tools_are_sent_as_functions(self, provider: OpenAIProvider) -> None:
        recorder = _Recorder(_completion())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(Message.user("go"),),
                tools=(
                    ToolSpec(
                        name="search_jobs",
                        description="Search postings",
                        parameters={"type": "object", "properties": {}},
                    ),
                ),
            ),
            model="gpt-4o-mini",
            timeout_s=30,
        )

        tool = recorder.payload["tools"][0]
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "search_jobs"
        assert recorder.payload["tool_choice"] == "auto"

    async def test_named_tool_choice(self, provider: OpenAIProvider) -> None:
        recorder = _Recorder(_completion())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(Message.user("go"),),
                tools=(
                    ToolSpec(
                        name="search_jobs",
                        description="d",
                        parameters={"type": "object"},
                    ),
                ),
                tool_choice="search_jobs",
            ),
            model="gpt-4o-mini",
            timeout_s=30,
        )
        assert recorder.payload["tool_choice"]["function"]["name"] == "search_jobs"

    async def test_assistant_tool_call_turn_round_trips(
        self, provider: OpenAIProvider
    ) -> None:
        """Tool arguments must be re-serialised as a JSON *string*."""
        recorder = _Recorder(_completion())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(
                    Message.user("find jobs"),
                    Message.assistant(
                        tool_calls=[
                            ToolCall(
                                id="call_1",
                                name="search_jobs",
                                arguments={"query": "sre"},
                            )
                        ]
                    ),
                    Message.tool_result(
                        tool_call_id="call_1", name="search_jobs", content="2 results"
                    ),
                ),
            ),
            model="gpt-4o-mini",
            timeout_s=30,
        )

        assistant = recorder.payload["messages"][1]
        assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {
            "query": "sre"
        }
        tool_message = recorder.payload["messages"][2]
        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == "call_1"

    async def test_tool_only_assistant_turn_omits_empty_content(
        self, provider: OpenAIProvider
    ) -> None:
        """The API rejects an empty content string on a tool-call turn."""
        recorder = _Recorder(_completion())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(
                    Message.user("go"),
                    Message.assistant(
                        tool_calls=[ToolCall(id="c1", name="t", arguments={})]
                    ),
                ),
            ),
            model="gpt-4o-mini",
            timeout_s=30,
        )
        assert "content" not in recorder.payload["messages"][1]

    async def test_sdk_retries_are_disabled(self, provider: OpenAIProvider) -> None:
        """Routing owns retries. Letting the SDK retry too would multiply the
        two limits and make the effective timeout unknowable."""
        assert provider._client.max_retries == 0


class TestResponseTranslation:
    async def test_text_usage_and_request_id(self, provider: OpenAIProvider) -> None:
        _install(
            provider, _Recorder(_completion(prompt_tokens=100, completion_tokens=20))
        )

        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gpt-4o-mini",
            timeout_s=30,
        )

        assert response.text == "hello"
        assert response.usage.input_tokens == 100
        assert response.usage.output_tokens == 20
        assert response.request_id == "chatcmpl-abc123"
        assert response.finish_reason is FinishReason.STOP

    async def test_cached_tokens_are_captured(self, provider: OpenAIProvider) -> None:
        _install(provider, _Recorder(_completion(prompt_tokens=100, cached_tokens=80)))
        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gpt-4o-mini",
            timeout_s=30,
        )
        assert response.usage.cached_input_tokens == 80

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("stop", FinishReason.STOP),
            ("length", FinishReason.LENGTH),
            ("tool_calls", FinishReason.TOOL_CALLS),
            ("content_filter", FinishReason.CONTENT_FILTER),
            ("something_new", FinishReason.UNKNOWN),
        ],
    )
    async def test_finish_reasons(
        self, provider: OpenAIProvider, raw: str, expected: FinishReason
    ) -> None:
        """An unrecognised value must map to UNKNOWN, not crash."""
        _install(provider, _Recorder(_completion(finish_reason=raw)))
        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gpt-4o-mini",
            timeout_s=30,
        )
        assert response.finish_reason is expected
        assert response.raw_finish_reason == raw

    async def test_tool_calls_are_parsed(self, provider: OpenAIProvider) -> None:
        from types import SimpleNamespace

        _install(
            provider,
            _Recorder(
                _completion(
                    content=None,
                    finish_reason="tool_calls",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_1",
                            function=SimpleNamespace(
                                name="search_jobs",
                                arguments='{"query": "sre", "limit": 3}',
                            ),
                        )
                    ],
                )
            ),
        )

        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gpt-4o-mini",
            timeout_s=30,
        )
        assert response.tool_calls[0].name == "search_jobs"
        assert response.tool_calls[0].arguments == {"query": "sre", "limit": 3}

    async def test_unparseable_tool_arguments_do_not_crash(
        self, provider: OpenAIProvider
    ) -> None:
        """Malformed arguments are a model failure, not a transport one. The
        call is kept with empty arguments so the tool layer rejects it with a
        specific, actionable error."""
        from types import SimpleNamespace

        _install(
            provider,
            _Recorder(
                _completion(
                    content=None,
                    finish_reason="tool_calls",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_1",
                            function=SimpleNamespace(
                                name="search_jobs", arguments="{not json"
                            ),
                        )
                    ],
                )
            ),
        )

        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gpt-4o-mini",
            timeout_s=30,
        )
        assert response.tool_calls[0].arguments == {}

    async def test_null_content_becomes_empty_string(
        self, provider: OpenAIProvider
    ) -> None:
        _install(provider, _Recorder(_completion(content=None)))
        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gpt-4o-mini",
            timeout_s=30,
        )
        assert response.text == ""


class TestErrorTranslation:
    """The mapping the retry policy depends on.

    Getting this wrong means either retrying a malformed request three times or
    giving up immediately on a transient 503.
    """

    @staticmethod
    def _raise(provider: OpenAIProvider, exc: Exception) -> None:
        async def failing(**_: Any) -> Any:
            raise exc

        provider._client.chat.completions.create = failing  # type: ignore[method-assign]

    async def test_rate_limit_is_retryable(self, provider: OpenAIProvider) -> None:
        import httpx
        import openai

        self._raise(
            provider,
            openai.RateLimitError(
                "429",
                response=httpx.Response(429, request=httpx.Request("POST", "http://x")),
                body=None,
            ),
        )
        with pytest.raises(LLMRateLimitError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert excinfo.value.retryable

    async def test_timeout_is_retryable(self, provider: OpenAIProvider) -> None:
        import httpx
        import openai

        self._raise(
            provider, openai.APITimeoutError(request=httpx.Request("POST", "http://x"))
        )
        with pytest.raises(LLMTimeoutError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert excinfo.value.retryable

    async def test_connection_error_is_retryable(
        self, provider: OpenAIProvider
    ) -> None:
        import httpx
        import openai

        self._raise(
            provider,
            openai.APIConnectionError(request=httpx.Request("POST", "http://x")),
        )
        with pytest.raises(LLMServerError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert excinfo.value.retryable

    async def test_authentication_error_is_not_retryable(
        self, provider: OpenAIProvider
    ) -> None:
        """The key will still be wrong in 500 ms."""
        import httpx
        import openai

        self._raise(
            provider,
            openai.AuthenticationError(
                "401",
                response=httpx.Response(401, request=httpx.Request("POST", "http://x")),
                body=None,
            ),
        )
        with pytest.raises(LLMBadRequestError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert not excinfo.value.retryable

    async def test_context_length_is_recognised_specifically(
        self, provider: OpenAIProvider
    ) -> None:
        """It must not be retried, and the caller can trim context and retry."""
        import httpx
        import openai

        self._raise(
            provider,
            openai.BadRequestError(
                "maximum context length is 128000 tokens",
                response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                body=None,
            ),
        )
        with pytest.raises(LLMContextLengthError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert not excinfo.value.retryable

    async def test_content_filter_is_recognised(self, provider: OpenAIProvider) -> None:
        import httpx
        import openai

        self._raise(
            provider,
            openai.BadRequestError(
                "your request was rejected by our content policy",
                response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                body=None,
            ),
        )
        with pytest.raises(LLMContentFilterError):
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )

    async def test_server_error_is_retryable(self, provider: OpenAIProvider) -> None:
        import httpx
        import openai

        self._raise(
            provider,
            openai.InternalServerError(
                "500",
                response=httpx.Response(500, request=httpx.Request("POST", "http://x")),
                body=None,
            ),
        )
        with pytest.raises(LLMServerError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert excinfo.value.retryable

    async def test_no_vendor_exception_escapes(self, provider: OpenAIProvider) -> None:
        """Anything unexpected still becomes an LLMError."""
        from careerlens.exceptions import LLMError

        self._raise(provider, RuntimeError("something entirely unexpected"))
        with pytest.raises(LLMError):
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
