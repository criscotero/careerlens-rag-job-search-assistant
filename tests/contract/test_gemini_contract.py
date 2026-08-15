"""Contract tests for the Gemini adapter.

These exist because `configs/models.yaml` and the adapter's own docstring claim
it is "kept wired and contract-tested". Before this file that claim was false:
the module had zero coverage, no tests, and the SDK was not even installed. A
provider adapter that has never been executed is not a fallback, it is a
liability — and an unbacked claim in a portfolio repository is worse than no
claim.

Requires the `gemini` extra. Skipped cleanly when it is absent, so the default
`uv sync` still gives a green suite.

No network: the SDK's transport is replaced, so what is pinned here is the
translation between our types and Gemini's — the thing that silently breaks on
an SDK upgrade.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

genai = pytest.importorskip(
    "google.genai", reason="requires the `gemini` extra: uv sync --extra gemini"
)

from careerlens.exceptions import (  # noqa: E402
    LLMContentFilterError,
    LLMError,
    LLMRateLimitError,
    LLMServerError,
    LLMTimeoutError,
)
from careerlens.infrastructure.providers.gemini_provider import (  # noqa: E402
    GeminiProvider,
    _to_gemini_schema,
)
from careerlens.llm.client import (  # noqa: E402
    FinishReason,
    LLMRequest,
    Message,
    ResponseFormat,
    ToolCall,
    ToolSpec,
)
from careerlens.llm.schemas.profile import ResumeProfile  # noqa: E402
from careerlens.llm.structured_output import build_json_schema  # noqa: E402

pytestmark = pytest.mark.contract


@pytest.fixture
def provider() -> GeminiProvider:
    return GeminiProvider(api_key="test-key-not-real")


class _Recorder:
    """Captures what the adapter asked the SDK to send."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict[str, Any] = {}

    async def generate_content(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return self.response


def _install(provider: GeminiProvider, recorder: _Recorder) -> None:
    provider._client.aio.models.generate_content = recorder.generate_content  # type: ignore[method-assign]


def _response(
    *,
    text: str | None = "hello",
    function_calls: list[Any] | None = None,
    finish_reason: str = "STOP",
    prompt_tokens: int = 20,
    output_tokens: int = 7,
    cached_tokens: int = 0,
) -> Any:
    parts: list[Any] = []
    if text is not None:
        parts.append(SimpleNamespace(text=text, function_call=None))
    for call in function_calls or []:
        parts.append(SimpleNamespace(text=None, function_call=call))

    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=parts), finish_reason=finish_reason
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            cached_content_token_count=cached_tokens,
        ),
        response_id="gemini-resp-123",
    )


class TestSchemaTranslation:
    """Gemini rejects unknown JSON Schema keys rather than ignoring them."""

    def test_strips_keys_gemini_rejects(self) -> None:
        cleaned = _to_gemini_schema(build_json_schema(ResumeProfile))
        rendered = str(cleaned)
        assert "additionalProperties" not in rendered
        assert "$defs" not in rendered
        assert "$schema" not in rendered

    def test_preserves_the_structure_that_matters(self) -> None:
        cleaned = _to_gemini_schema(build_json_schema(ResumeProfile))
        assert cleaned["type"] == "object"
        assert "skills" in cleaned["properties"]
        assert "required" in cleaned

    def test_recurses_into_nested_objects_and_arrays(self) -> None:
        schema = {
            "type": "object",
            "title": "drop me",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {"x": {"type": "string", "default": "drop"}},
                    },
                }
            },
        }
        cleaned = _to_gemini_schema(schema)
        assert "title" not in cleaned
        item = cleaned["properties"]["items"]["items"]
        assert "additionalProperties" not in item
        assert "default" not in item["properties"]["x"]

    def test_the_sdk_accepts_our_cleaned_schema(self) -> None:
        """The check that actually matters: it must survive SDK validation."""
        from google.genai import types

        types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_to_gemini_schema(build_json_schema(ResumeProfile)),
        )


class TestRequestTranslation:
    async def test_system_message_becomes_system_instruction(
        self, provider: GeminiProvider
    ) -> None:
        """Gemini has no system *turn*; it takes a separate field."""
        recorder = _Recorder(_response())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(Message.system("be precise"), Message.user("hi")),
                temperature=0.25,
                max_output_tokens=321,
            ),
            model="gemini-2.0-flash",
            timeout_s=30,
        )

        config = recorder.kwargs["config"]
        assert config.system_instruction == "be precise"
        assert config.temperature == 0.25
        assert config.max_output_tokens == 321
        # The system turn must not also appear in contents.
        assert len(recorder.kwargs["contents"]) == 1

    async def test_assistant_role_is_renamed_to_model(
        self, provider: GeminiProvider
    ) -> None:
        recorder = _Recorder(_response())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(
                    Message.user("hi"),
                    Message.assistant("hello back"),
                    Message.user("again"),
                )
            ),
            model="gemini-2.0-flash",
            timeout_s=30,
        )
        assert [c.role for c in recorder.kwargs["contents"]] == [
            "user",
            "model",
            "user",
        ]

    async def test_tool_call_and_result_round_trip(
        self, provider: GeminiProvider
    ) -> None:
        recorder = _Recorder(_response())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(
                    Message.user("find jobs"),
                    Message.assistant(
                        tool_calls=[
                            ToolCall(
                                id="c1", name="search_jobs", arguments={"query": "sre"}
                            )
                        ]
                    ),
                    Message.tool_result(
                        tool_call_id="c1", name="search_jobs", content="2 results"
                    ),
                )
            ),
            model="gemini-2.0-flash",
            timeout_s=30,
        )

        contents = recorder.kwargs["contents"]
        assert len(contents) == 3
        assert contents[1].role == "model"
        assert contents[1].parts[0].function_call.name == "search_jobs"
        # A tool result is a user-role function_response in Gemini's format.
        assert contents[2].role == "user"
        assert contents[2].parts[0].function_response is not None

    async def test_tools_are_declared(self, provider: GeminiProvider) -> None:
        recorder = _Recorder(_response())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(Message.user("go"),),
                tools=(
                    ToolSpec(
                        name="search_jobs",
                        description="Search postings",
                        parameters={
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    ),
                ),
            ),
            model="gemini-2.0-flash",
            timeout_s=30,
        )

        declarations = recorder.kwargs["config"].tools[0].function_declarations
        assert declarations[0].name == "search_jobs"

    async def test_structured_output_sets_json_mime_and_schema(
        self, provider: GeminiProvider
    ) -> None:
        recorder = _Recorder(_response(text='{"ok": true}'))
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(
                messages=(Message.user("extract"),),
                response_format=ResponseFormat(
                    name="Result",
                    schema={
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                    },
                ),
            ),
            model="gemini-2.0-flash",
            timeout_s=30,
        )

        config = recorder.kwargs["config"]
        assert config.response_mime_type == "application/json"
        assert config.response_schema is not None

    async def test_timeout_is_passed_through_as_milliseconds(
        self, provider: GeminiProvider
    ) -> None:
        """Gemini takes milliseconds; routing.py works in seconds."""
        recorder = _Recorder(_response())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=12,
        )
        assert recorder.kwargs["config"].http_options.timeout == 12_000

    async def test_stop_sequences_pass_through(self, provider: GeminiProvider) -> None:
        recorder = _Recorder(_response())
        _install(provider, recorder)

        await provider.complete(
            LLMRequest(messages=(Message.user("hi"),), stop=("HALT",)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )
        assert recorder.kwargs["config"].stop_sequences == ["HALT"]


class TestResponseTranslation:
    async def test_text_usage_and_request_id(self, provider: GeminiProvider) -> None:
        _install(provider, _Recorder(_response(prompt_tokens=120, output_tokens=30)))

        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )

        assert response.text == "hello"
        assert response.usage.input_tokens == 120
        assert response.usage.output_tokens == 30
        assert response.request_id == "gemini-resp-123"
        assert response.finish_reason is FinishReason.STOP

    async def test_cached_tokens_are_captured(self, provider: GeminiProvider) -> None:
        _install(provider, _Recorder(_response(cached_tokens=64)))
        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )
        assert response.usage.cached_input_tokens == 64

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("STOP", FinishReason.STOP),
            ("MAX_TOKENS", FinishReason.LENGTH),
            ("SAFETY", FinishReason.CONTENT_FILTER),
            ("RECITATION", FinishReason.CONTENT_FILTER),
            ("SOMETHING_NEW", FinishReason.UNKNOWN),
        ],
    )
    async def test_finish_reasons(
        self, provider: GeminiProvider, raw: str, expected: FinishReason
    ) -> None:
        _install(provider, _Recorder(_response(finish_reason=raw)))
        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )
        assert response.finish_reason is expected

    async def test_enum_style_finish_reason_is_handled(
        self, provider: GeminiProvider
    ) -> None:
        """The SDK may hand back `FinishReason.STOP` rather than `"STOP"`."""
        _install(
            provider, _Recorder(_response(finish_reason="FinishReason.MAX_TOKENS"))
        )
        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )
        assert response.finish_reason is FinishReason.LENGTH

    async def test_function_calls_are_parsed(self, provider: GeminiProvider) -> None:
        call = SimpleNamespace(
            id=None, name="search_jobs", args={"query": "sre", "limit": 3}
        )
        _install(
            provider,
            _Recorder(
                _response(text=None, function_calls=[call], finish_reason="STOP")
            ),
        )

        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )

        assert response.tool_calls[0].name == "search_jobs"
        assert response.tool_calls[0].arguments == {"query": "sre", "limit": 3}
        # An id is synthesised when Gemini omits one; the agent loop needs it to
        # bind the result back to its request.
        assert response.tool_calls[0].id
        assert response.finish_reason is FinishReason.TOOL_CALLS

    async def test_multipart_text_is_concatenated(
        self, provider: GeminiProvider
    ) -> None:
        response_obj = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(text="part one ", function_call=None),
                            SimpleNamespace(text="part two", function_call=None),
                        ]
                    ),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=None,
            response_id=None,
        )
        _install(provider, _Recorder(response_obj))

        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )
        assert response.text == "part one part two"

    async def test_no_candidates_raises(self, provider: GeminiProvider) -> None:
        empty = SimpleNamespace(candidates=[], usage_metadata=None, response_id=None)
        _install(provider, _Recorder(empty))

        with pytest.raises(LLMError):
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)),
                model="gemini-2.0-flash",
                timeout_s=30,
            )

    async def test_missing_usage_metadata_is_tolerated(
        self, provider: GeminiProvider
    ) -> None:
        response_obj = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="hi", function_call=None)]
                    ),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=None,
            response_id=None,
        )
        _install(provider, _Recorder(response_obj))

        response = await provider.complete(
            LLMRequest(messages=(Message.user("hi"),)),
            model="gemini-2.0-flash",
            timeout_s=30,
        )
        assert response.usage.input_tokens == 0


class TestErrorTranslation:
    """The mapping the retry policy depends on."""

    async def _raises(self, provider: GeminiProvider, exc: Exception) -> None:
        _install(provider, _Recorder(error=exc))

    async def test_quota_error_is_retryable(self, provider: GeminiProvider) -> None:
        await self._raises(provider, RuntimeError("429 RESOURCE_EXHAUSTED: quota"))
        with pytest.raises(LLMRateLimitError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert excinfo.value.retryable

    async def test_timeout_is_retryable(self, provider: GeminiProvider) -> None:
        await self._raises(provider, TimeoutError("deadline exceeded"))
        with pytest.raises(LLMTimeoutError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert excinfo.value.retryable

    async def test_safety_block_is_content_filter(
        self, provider: GeminiProvider
    ) -> None:
        await self._raises(provider, RuntimeError("blocked by safety settings"))
        with pytest.raises(LLMContentFilterError):
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )

    async def test_server_error_is_retryable(self, provider: GeminiProvider) -> None:
        error = RuntimeError("internal error")
        error.code = 503  # type: ignore[attr-defined]
        await self._raises(provider, error)
        with pytest.raises(LLMServerError) as excinfo:
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )
        assert excinfo.value.retryable

    async def test_no_vendor_exception_escapes(self, provider: GeminiProvider) -> None:
        await self._raises(provider, ValueError("something entirely unexpected"))
        with pytest.raises(LLMError):
            await provider.complete(
                LLMRequest(messages=(Message.user("hi"),)), model="m", timeout_s=5
            )


class TestProviderWiring:
    def test_gemini_is_registered_and_constructible(self, settings) -> None:  # type: ignore[no-untyped-def]
        """Switching providers must be a config change, not a code change."""
        from pydantic import SecretStr

        from careerlens.infrastructure.providers import build_providers

        changed = settings.model_copy(deep=True)
        changed.llm.roles = dict.fromkeys(changed.llm.roles, "gemini-2.0-flash")
        changed.google_api_key = SecretStr("test-key")

        providers = build_providers(changed)
        assert providers["gemini"].name == "gemini"
