"""The LLM boundary: schemas, structured output, budgets, retries, caching."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel, Field

from careerlens.exceptions import (
    BudgetExceededError,
    ConfigurationError,
    LLMContextLengthError,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    StructuredOutputError,
)
from careerlens.infrastructure.providers.fake_provider import FakeProvider
from careerlens.llm.cache import CompletionCache
from careerlens.llm.client import FinishReason, LLMRequest, LLMResponse, Message, Usage
from careerlens.llm.models import count_tokens, estimate_cost_usd
from careerlens.llm.reliability import RequestBudget, RetryPolicy, call_with_retries
from careerlens.llm.routing import RoutedLLMClient
from careerlens.llm.structured_output import (
    build_json_schema,
    extract_json_object,
    generate_structured,
    parse_into,
)

pytestmark = pytest.mark.unit


class Sample(BaseModel):
    name: str
    score: float = Field(ge=0, le=1)
    tags: list[str] = []
    note: str | None = None


class TestJsonSchemaDerivation:
    def test_every_property_is_required(self) -> None:
        """Strict structured output requires it; optionality is via nullability."""
        schema = build_json_schema(Sample)
        assert set(schema["required"]) == set(schema["properties"])

    def test_objects_are_closed(self) -> None:
        assert build_json_schema(Sample)["additionalProperties"] is False

    def test_refs_are_inlined(self) -> None:
        """Providers vary in $ref support; inlining sidesteps the question."""
        from careerlens.llm.schemas.profile import ResumeProfile

        schema = build_json_schema(ResumeProfile)
        assert "$defs" not in schema
        assert "$ref" not in str(schema)


class TestJsonExtraction:
    def test_plain_object(self) -> None:
        assert extract_json_object('{"a": 1}') == '{"a": 1}'

    def test_fenced_block(self) -> None:
        assert extract_json_object('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_prose_wrapper(self) -> None:
        text = 'Sure! Here is the result:\n{"a": 1}\nLet me know if that helps.'
        assert extract_json_object(text) == '{"a": 1}'

    def test_braces_inside_strings_do_not_break_matching(self) -> None:
        """A job title containing `{` defeats the naive regex approach."""
        payload = '{"title": "Engineer {Level 3}", "n": 1}'
        assert extract_json_object(f"prefix {payload} suffix") == payload

    def test_escaped_quotes(self) -> None:
        payload = '{"note": "she said \\"hi\\" loudly"}'
        assert extract_json_object(payload) == payload

    def test_nested_objects(self) -> None:
        payload = '{"a": {"b": {"c": 1}}}'
        assert extract_json_object(payload) == payload

    def test_no_json_returns_none(self) -> None:
        assert extract_json_object("I cannot help with that.") is None
        assert extract_json_object("") is None

    def test_unterminated_object_returns_none(self) -> None:
        """A truncated response must be detectable, not silently half-parsed."""
        assert extract_json_object('{"a": 1, "b":') is None


class TestParsing:
    def test_valid(self) -> None:
        parsed = parse_into(
            Sample, '{"name": "x", "score": 0.5, "tags": [], "note": null}'
        )
        assert parsed.name == "x"

    def test_schema_violation_reports_the_field(self) -> None:
        with pytest.raises(StructuredOutputError) as excinfo:
            parse_into(Sample, '{"name": "x", "score": 9.9}')
        assert any("score" in v for v in excinfo.value.context["violations"])

    def test_non_object_json_rejected(self) -> None:
        with pytest.raises(StructuredOutputError):
            parse_into(Sample, "[1, 2, 3]")

    def test_prose_rejected(self) -> None:
        with pytest.raises(StructuredOutputError):
            parse_into(Sample, "Sorry, I cannot do that.")


class TestBudget:
    def test_call_limit(self) -> None:
        budget = RequestBudget(max_calls=2)
        budget.charge(tokens=10, cost_usd=0.0)
        budget.charge(tokens=10, cost_usd=0.0)
        with pytest.raises(BudgetExceededError) as excinfo:
            budget.check()
        assert excinfo.value.context["limit_type"] == "calls"

    def test_token_limit(self) -> None:
        budget = RequestBudget(max_tokens=100)
        budget.charge(tokens=150, cost_usd=0.0)
        with pytest.raises(BudgetExceededError) as excinfo:
            budget.check()
        assert excinfo.value.context["limit_type"] == "tokens"

    def test_cost_limit(self) -> None:
        budget = RequestBudget(max_cost_usd=0.01)
        budget.charge(tokens=1, cost_usd=0.02)
        with pytest.raises(BudgetExceededError) as excinfo:
            budget.check()
        assert excinfo.value.context["limit_type"] == "cost_usd"

    def test_charge_never_raises(self) -> None:
        """The spend already happened; refusing to record it loses the fact."""
        budget = RequestBudget(max_tokens=1)
        budget.charge(tokens=10_000, cost_usd=99.0)
        assert budget.tokens_used == 10_000


class TestRetryPolicy:
    def test_retries_only_retryable_errors(self) -> None:
        policy = RetryPolicy(max_attempts=3)
        assert policy.should_retry(LLMRateLimitError("x"), attempt=1)
        assert policy.should_retry(LLMTimeoutError("x"), attempt=1)
        assert not policy.should_retry(LLMContextLengthError("x"), attempt=1)

    def test_stops_at_max_attempts(self) -> None:
        policy = RetryPolicy(max_attempts=3)
        assert not policy.should_retry(LLMRateLimitError("x"), attempt=3)

    def test_backoff_is_bounded_and_jittered(self) -> None:
        policy = RetryPolicy(base_delay_s=1.0, max_delay_s=4.0, factor=2.0)
        for attempt in range(1, 8):
            assert 0.0 <= policy.delay_for(attempt) <= 4.0

    async def test_succeeds_after_transient_failures(self) -> None:
        attempts = 0

        async def flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise LLMRateLimitError("slow down")
            return "ok"

        result, count, _ = await call_with_retries(
            flaky, policy=RetryPolicy(max_attempts=4, base_delay_s=0.001), timeout_s=5
        )
        assert result == "ok"
        assert count == 3

    async def test_gives_up_and_raises_the_last_error(self) -> None:
        async def always_fails() -> str:
            raise LLMRateLimitError("nope")

        with pytest.raises(LLMRateLimitError):
            await call_with_retries(
                always_fails,
                policy=RetryPolicy(max_attempts=2, base_delay_s=0.001),
                timeout_s=5,
            )

    async def test_timeout_becomes_llm_timeout_error(self) -> None:
        async def slow() -> str:
            await asyncio.sleep(5)
            return "never"

        with pytest.raises(LLMTimeoutError):
            await call_with_retries(
                slow,
                policy=RetryPolicy(max_attempts=1, base_delay_s=0.001),
                timeout_s=0.01,
            )


class TestCache:
    def _request(self, text: str, temperature: float = 0.0) -> LLMRequest:
        return LLMRequest(
            messages=(Message.user(text),), role="answer", temperature=temperature
        )

    def _response(self, text: str = "hello") -> LLMResponse:
        return LLMResponse(text=text, finish_reason=FinishReason.STOP)

    def test_hit_and_miss(self) -> None:
        cache = CompletionCache(max_entries=4)
        request = self._request("hi")
        assert cache.get(request) is None
        cache.put(request, self._response())
        hit = cache.get(request)
        assert hit is not None
        assert hit.cached is True
        assert hit.latency_ms == 0.0

    def test_non_deterministic_requests_are_not_cached(self) -> None:
        cache = CompletionCache(max_entries=4)
        request = self._request("hi", temperature=0.7)
        cache.put(request, self._response())
        assert cache.get(request) is None

    def test_trace_metadata_does_not_split_the_key(self) -> None:
        """Two identical questions must share an entry."""
        cache = CompletionCache(max_entries=4)
        base = self._request("hi")
        tagged = base.model_copy(update={"metadata": {"request_id": "abc"}})
        cache.put(base, self._response())
        assert cache.get(tagged) is not None

    def test_truncated_responses_are_not_cached(self) -> None:
        """Caching a truncation makes a transient failure permanent."""
        cache = CompletionCache(max_entries=4)
        request = self._request("hi")
        cache.put(
            request, LLMResponse(text="partial", finish_reason=FinishReason.LENGTH)
        )
        assert cache.get(request) is None

    def test_lru_eviction(self) -> None:
        cache = CompletionCache(max_entries=2)
        for i in range(3):
            cache.put(self._request(f"q{i}"), self._response())
        assert len(cache) == 2
        assert cache.get(self._request("q0")) is None

    def test_disabled_cache(self) -> None:
        cache = CompletionCache(max_entries=0)
        request = self._request("hi")
        cache.put(request, self._response())
        assert cache.get(request) is None


class TestCostAccounting:
    def test_cost_arithmetic(self) -> None:
        from careerlens.config import ModelSpec

        spec = ModelSpec(
            provider="openai",
            model="gpt-4o-mini",
            context_window=128_000,
            max_output_tokens=16_384,
            input_usd_per_mtok=0.15,
            output_usd_per_mtok=0.60,
        )
        usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
        assert estimate_cost_usd(usage, spec) == pytest.approx(0.75)

    def test_cached_input_is_discounted(self) -> None:
        from careerlens.config import ModelSpec

        spec = ModelSpec(
            provider="openai",
            model="m",
            context_window=1000,
            max_output_tokens=100,
            input_usd_per_mtok=1.0,
            output_usd_per_mtok=0.0,
        )
        full = estimate_cost_usd(Usage(input_tokens=1_000_000), spec)
        half_cached = estimate_cost_usd(
            Usage(input_tokens=1_000_000, cached_input_tokens=1_000_000), spec
        )
        assert half_cached == pytest.approx(full * 0.5)

    def test_token_counting_is_monotonic(self) -> None:
        assert count_tokens("") == 0
        assert count_tokens("hello") >= 1
        assert count_tokens("hello " * 100) > count_tokens("hello")


class TestRoutedClient:
    async def test_role_resolves_to_model(self, settings, fake_provider) -> None:  # type: ignore[no-untyped-def]
        client = RoutedLLMClient(settings=settings, providers={"fake": fake_provider})
        spec = client.resolve(LLMRequest(messages=(Message.user("hi"),), role="answer"))
        assert spec.provider == "fake"

    async def test_unknown_role_is_a_configuration_error(self, llm_client) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ConfigurationError):
            llm_client.resolve(LLMRequest(messages=(Message.user("x"),), role="nope"))

    async def test_budget_is_charged(self, llm_client, budget) -> None:  # type: ignore[no-untyped-def]
        await llm_client.generate(
            LLMRequest(messages=(Message.user("hello"),), role="answer"), budget=budget
        )
        assert budget.calls == 1
        assert budget.tokens_used > 0

    async def test_exhausted_budget_blocks_the_call(self, llm_client) -> None:  # type: ignore[no-untyped-def]
        spent = RequestBudget(max_calls=1)
        spent.charge(tokens=1, cost_usd=0.0)
        with pytest.raises(BudgetExceededError):
            await llm_client.generate(
                LLMRequest(messages=(Message.user("x"),), role="answer"), budget=spent
            )

    async def test_output_tokens_are_clamped_to_config(
        self, settings, fake_provider
    ) -> None:  # type: ignore[no-untyped-def]
        settings.llm.max_output_tokens = 64
        client = RoutedLLMClient(settings=settings, providers={"fake": fake_provider})
        await client.generate(
            LLMRequest(
                messages=(Message.user("x"),), role="answer", max_output_tokens=99_999
            )
        )
        assert fake_provider.calls[0].max_output_tokens == 64

    async def test_oversized_prompt_fails_before_the_network(
        self, settings, fake_provider
    ) -> None:  # type: ignore[no-untyped-def]
        """Catching this locally turns a provider 400 into a recoverable state."""
        settings.models["fake"] = settings.models["fake"].model_copy(
            update={"context_window": 50}
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": fake_provider})
        with pytest.raises(LLMContextLengthError):
            await client.generate(
                LLMRequest(messages=(Message.user("word " * 5000),), role="answer")
            )
        assert fake_provider.calls == []

    async def test_provider_failure_surfaces_after_retries(self, settings) -> None:  # type: ignore[no-untyped-def]
        settings.llm.max_attempts = 2
        settings.llm.backoff_base_s = 0.001
        provider = FakeProvider(
            scripted=[LLMRateLimitError("429"), LLMRateLimitError("429")]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        with pytest.raises(LLMRateLimitError):
            await client.generate(
                LLMRequest(messages=(Message.user("x"),), role="answer")
            )
        assert len(provider.calls) == 2


class TestStructuredGeneration:
    async def test_returns_a_validated_instance(self, llm_client, budget) -> None:  # type: ignore[no-untyped-def]
        from careerlens.llm.schemas.profile import ResumeProfile

        profile, response = await generate_structured(
            llm_client,
            LLMRequest(messages=(Message.user("extract"),), role="extract"),
            ResumeProfile,
            budget=budget,
        )
        assert isinstance(profile, ResumeProfile)
        assert response.usage.total_tokens > 0

    async def test_repairs_once_then_succeeds(self, settings, budget) -> None:  # type: ignore[no-untyped-def]
        provider = FakeProvider(
            scripted=[
                LLMResponse(text="not json at all", finish_reason=FinishReason.STOP),
                LLMResponse(
                    text='{"name": "ok", "score": 0.5, "tags": [], "note": null}',
                    finish_reason=FinishReason.STOP,
                ),
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        parsed, _ = await generate_structured(
            client,
            LLMRequest(messages=(Message.user("x"),), role="extract"),
            Sample,
            budget=budget,
        )
        assert parsed.name == "ok"
        assert len(provider.calls) == 2

    async def test_repair_is_attempted_exactly_once(self, settings, budget) -> None:  # type: ignore[no-untyped-def]
        """A second failure means the prompt or schema is wrong; looping only
        spends money confirming that."""
        provider = FakeProvider(
            scripted=[
                LLMResponse(text="garbage", finish_reason=FinishReason.STOP),
                LLMResponse(text="still garbage", finish_reason=FinishReason.STOP),
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        with pytest.raises(StructuredOutputError):
            await generate_structured(
                client,
                LLMRequest(messages=(Message.user("x"),), role="extract"),
                Sample,
                budget=budget,
            )
        assert len(provider.calls) == 2

    async def test_truncation_is_not_treated_as_a_schema_error(
        self, settings, budget
    ) -> None:  # type: ignore[no-untyped-def]
        """Retrying an identical request would truncate identically."""
        provider = FakeProvider(
            scripted=[
                LLMResponse(text='{"name": "x"', finish_reason=FinishReason.LENGTH)
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        with pytest.raises(StructuredOutputError) as excinfo:
            await generate_structured(
                client,
                LLMRequest(messages=(Message.user("x"),), role="extract"),
                Sample,
                budget=budget,
            )
        assert "truncated" in excinfo.value.message.lower()
        assert len(provider.calls) == 1

    async def test_provider_errors_propagate(self, settings, budget) -> None:  # type: ignore[no-untyped-def]
        settings.llm.max_attempts = 1
        provider = FakeProvider(scripted=[LLMError("boom")])
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        with pytest.raises(LLMError):
            await generate_structured(
                client,
                LLMRequest(messages=(Message.user("x"),), role="extract"),
                Sample,
                budget=budget,
            )
