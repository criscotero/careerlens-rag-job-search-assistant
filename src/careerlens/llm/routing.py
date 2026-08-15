"""Model routing and the one place a provider is actually called.

`RoutedLLMClient` is the sole implementation of `LLMClient` used by the
application. It resolves a logical role to a concrete model and then applies, in
order: budget check, cache lookup, context pre-flight, concurrency limit,
timeout, bounded retry, cost accounting, metrics, and tracing.

Routing exists because the roles have genuinely different requirements, not to
look sophisticated:

* `extract` -- short, schema-constrained, high volume. The cheap model is
  indistinguishable here because the JSON schema does the hard part.
* `answer` -- the request path. Cheap model plus good retrieval beat expensive
  model plus poor retrieval on this task; see docs/evaluation.md.
* `draft`  -- prose quality is the product; the escalation target if drafting
  quality regresses.
* `judge`  -- offline only, so a stronger and pricier model is affordable.

A role that resolves to the same model as another costs nothing. The value is
that changing one of them is a config edit, not a code change.
"""

from __future__ import annotations

import time
from typing import Any

from careerlens.config import ModelSpec, Settings
from careerlens.exceptions import (
    ConfigurationError,
    LLMContextLengthError,
    LLMError,
)
from careerlens.llm.cache import CompletionCache
from careerlens.llm.client import (
    LLMRequest,
    LLMResponse,
    Provider,
)
from careerlens.llm.models import (
    clamp_output_tokens,
    estimate_cost_usd,
    fits_in_context,
)
from careerlens.llm.reliability import (
    ConcurrencyLimiter,
    RequestBudget,
    RetryPolicy,
    call_with_retries,
)
from careerlens.observability import get_logger, record_llm_call, span
from careerlens.observability.metrics import llm_in_flight

log = get_logger(__name__)


class RoutedLLMClient:
    """The application's `LLMClient`.

    Holds one provider adapter per configured provider name. Providers are
    injected rather than constructed here so that tests, the evaluation harness,
    and `make demo` can supply the deterministic fake without patching imports.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        providers: dict[str, Provider],
        cache: CompletionCache | None = None,
    ) -> None:
        self._settings = settings
        self._providers = providers
        self._cache = cache or CompletionCache(
            settings.llm.cache_max_entries if settings.llm.cache_enabled else 0
        )
        self._retry = RetryPolicy(
            max_attempts=settings.llm.max_attempts,
            base_delay_s=settings.llm.backoff_base_s,
            max_delay_s=settings.llm.backoff_max_s,
        )
        self._limiter = ConcurrencyLimiter(limit=settings.llm.max_concurrency)

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #
    def resolve(self, request: LLMRequest) -> ModelSpec:
        """Pick the model for a request.

        An explicit `request.model` wins -- that is how the benchmark harness
        compares models without rewriting config -- otherwise the role decides.
        """
        if request.model:
            spec = self._settings.models.get(request.model)
            if spec is None:
                raise ConfigurationError(
                    "Request pinned an unregistered model",
                    model=request.model,
                    known_models=sorted(self._settings.models),
                )
            return spec
        return self._settings.model_for_role(request.role)

    def _provider_for(self, spec: ModelSpec) -> Provider:
        provider = self._providers.get(spec.provider)
        if provider is None:
            raise ConfigurationError(
                "No adapter registered for provider",
                provider=spec.provider,
                available=sorted(self._providers),
            )
        return provider

    @property
    def cache(self) -> CompletionCache:
        return self._cache

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #
    async def generate(
        self,
        request: LLMRequest,
        *,
        budget: RequestBudget | None = None,
    ) -> LLMResponse:
        """Execute one model call end to end.

        `budget` is optional so that `RoutedLLMClient` still satisfies the
        `LLMClient` protocol, but every application code path passes one.
        """
        spec = self.resolve(request)
        provider = self._provider_for(spec)

        if budget is not None:
            budget.check()

        cached = self._cache.get(request)
        if cached is not None:
            log.debug("llm.cache_hit", model=spec.model, llm_role=request.role)
            record_llm_call(
                role=request.role,
                provider=spec.provider,
                model=spec.model,
                outcome="cache_hit",
                latency_s=0.0,
                cached=True,
            )
            return cached

        prepared = self._prepare(request, spec, budget)
        timeout_s = prepared.timeout_s or self._settings.llm.request_timeout_s

        started = time.perf_counter()
        retry_reason = ""

        with span(
            "llm.generate",
            llm_role=request.role,
            model=spec.model,
            provider=spec.provider,
            prompt_name=request.prompt_name,
            prompt_version=request.prompt_version,
        ) as active_span:

            async def attempt() -> LLMResponse:
                async with self._limiter:
                    llm_in_flight.inc()
                    try:
                        return await provider.complete(
                            prepared, model=spec.model, timeout_s=timeout_s
                        )
                    finally:
                        llm_in_flight.dec()

            try:
                response, attempts, retry_reason = await call_with_retries(
                    attempt, policy=self._retry, timeout_s=timeout_s
                )
            except LLMError as exc:
                elapsed = time.perf_counter() - started
                record_llm_call(
                    role=request.role,
                    provider=spec.provider,
                    model=spec.model,
                    outcome=exc.error_code,
                    latency_s=elapsed,
                    retries=self._retry.max_attempts - 1,
                    retry_reason=type(exc).__name__,
                )
                active_span.set(error_code=exc.error_code)
                raise

            elapsed = time.perf_counter() - started
            enriched = self._finalise(
                response,
                request=prepared,
                spec=spec,
                latency_ms=elapsed * 1000.0,
                attempts=attempts,
            )

            if budget is not None:
                budget.charge(
                    tokens=enriched.usage.total_tokens, cost_usd=enriched.cost_usd
                )

            record_llm_call(
                role=request.role,
                provider=spec.provider,
                model=spec.model,
                outcome="ok",
                latency_s=elapsed,
                input_tokens=enriched.usage.input_tokens,
                output_tokens=enriched.usage.output_tokens,
                cost_usd=enriched.cost_usd,
                retries=attempts - 1,
                retry_reason=retry_reason,
            )
            active_span.set(**enriched.as_log_fields())

            if enriched.truncated:
                # Not an error here -- structured_output turns it into one --
                # but always worth a signal, since it silently degrades answers.
                log.warning(
                    "llm.output_truncated",
                    model=spec.model,
                    llm_role=request.role,
                    max_output_tokens=prepared.max_output_tokens,
                )

            self._cache.put(prepared, enriched)
            return enriched

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _prepare(
        self, request: LLMRequest, spec: ModelSpec, budget: RequestBudget | None
    ) -> LLMRequest:
        """Apply configured ceilings and check the context window."""
        max_output = clamp_output_tokens(
            request.max_output_tokens, spec, self._settings.llm.max_output_tokens
        )
        if budget is not None:
            # Never let one call consume the whole remaining token budget.
            max_output = max(1, min(max_output, budget.remaining_tokens()))

        if request.response_format and not spec.supports_structured_output:
            raise ConfigurationError(
                "Model does not support structured output but a schema was requested",
                model=spec.model,
                schema=request.response_format.name,
            )
        if request.tools and not spec.supports_tools:
            raise ConfigurationError(
                "Model does not support tool calling but tools were supplied",
                model=spec.model,
                tools=[t.name for t in request.tools],
            )

        fits, prompt_tokens = fits_in_context(
            request.messages, spec, reserve_output_tokens=max_output
        )
        if not fits:
            raise LLMContextLengthError(
                "Prompt does not fit the model's context window",
                model=spec.model,
                prompt_tokens=prompt_tokens,
                context_window=spec.context_window,
                reserved_output_tokens=max_output,
            )

        return request.model_copy(
            update={
                "max_output_tokens": max_output,
                "timeout_s": request.timeout_s or self._settings.llm.request_timeout_s,
            }
        )

    def _finalise(
        self,
        response: LLMResponse,
        *,
        request: LLMRequest,
        spec: ModelSpec,
        latency_ms: float,
        attempts: int,
    ) -> LLMResponse:
        """Attach accounting and provenance the provider does not know about."""
        return response.model_copy(
            update={
                "provider": spec.provider,
                "model": spec.model,
                "role": request.role,
                "cost_usd": estimate_cost_usd(response.usage, spec),
                "latency_ms": latency_ms,
                "attempts": attempts,
                "prompt_name": request.prompt_name,
                "prompt_version": request.prompt_version,
            }
        )

    async def aclose(self) -> None:
        for provider in self._providers.values():
            await provider.aclose()

    def stats(self) -> dict[str, Any]:
        return {
            "cache_entries": len(self._cache),
            "cache_hit_rate": round(self._cache.hit_rate, 3),
            "providers": sorted(self._providers),
        }
