"""Token counting and cost estimation.

Cost is computed from the price table in `configs/models.yaml` rather than read
back from the provider, so it is available synchronously, works offline, and can
be asserted on in tests. It is an *estimate*: treat provider billing as truth and
these numbers as the operational signal.

Token counting uses tiktoken when the encoding is available and falls back to a
character heuristic otherwise. The fallback exists so that budget enforcement
still functions in an air-gapped environment; it is documented as approximate
and only used for pre-flight checks, never for billing.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

from careerlens.config import ModelSpec
from careerlens.llm.client import Message, Usage

#: Rough bytes-per-token for English prose with the o200k/cl100k families.
#: Used only when tiktoken cannot be loaded.
_FALLBACK_CHARS_PER_TOKEN = 4.0

#: Per-message framing overhead in the chat format (role markers, separators).
_MESSAGE_OVERHEAD_TOKENS = 4
#: Tokens the model itself adds to prime the reply.
_REPLY_PRIMING_TOKENS = 3


@functools.lru_cache(maxsize=8)
def _encoding_for(model: str) -> object | None:
    """Load a tiktoken encoding, or None if unavailable."""
    try:
        import tiktoken
    except ImportError:  # pragma: no cover - tiktoken is a hard dependency
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        try:
            return tiktoken.get_encoding("o200k_base")
        except Exception:
            return None
    except Exception:
        return None


def count_tokens(text: str, *, model: str = "gpt-4o-mini") -> int:
    """Approximate token count for a string."""
    if not text:
        return 0
    encoding = _encoding_for(model)
    if encoding is not None:
        return len(encoding.encode(text))  # type: ignore[attr-defined]
    return max(1, round(len(text) / _FALLBACK_CHARS_PER_TOKEN))


def count_message_tokens(
    messages: Sequence[Message], *, model: str = "gpt-4o-mini"
) -> int:
    """Approximate prompt size for a conversation.

    Includes per-message framing so that context-window pre-flight checks are
    conservative rather than optimistic -- an underestimate here surfaces as a
    provider-side context-length error, which is exactly what the check exists
    to prevent.
    """
    total = _REPLY_PRIMING_TOKENS
    for message in messages:
        total += _MESSAGE_OVERHEAD_TOKENS
        total += count_tokens(message.content, model=model)
        for call in message.tool_calls:
            total += count_tokens(call.name, model=model)
            total += count_tokens(str(call.arguments), model=model)
    return total


def estimate_cost_usd(usage: Usage, spec: ModelSpec) -> float:
    """Convert token usage to USD using the configured price table.

    Cached input tokens are billed at the provider's discounted rate where one
    exists; we conservatively assume no discount unless the provider reports
    cached tokens separately, in which case they are charged at 50% -- the
    prevailing rate for prompt caching at the time of writing.
    """
    billable_input = max(0, usage.input_tokens - usage.cached_input_tokens)
    cost = billable_input / 1_000_000 * spec.input_usd_per_mtok
    cost += usage.cached_input_tokens / 1_000_000 * spec.input_usd_per_mtok * 0.5
    cost += usage.output_tokens / 1_000_000 * spec.output_usd_per_mtok
    return cost


def fits_in_context(
    messages: Sequence[Message],
    spec: ModelSpec,
    *,
    reserve_output_tokens: int,
) -> tuple[bool, int]:
    """Pre-flight context check.

    Returns ``(fits, prompt_tokens)``. Catching this locally turns a provider
    400 into a recoverable condition: the caller can trim retrieved context and
    try again rather than failing the user's request.
    """
    prompt_tokens = count_message_tokens(messages, model=spec.model)
    headroom = spec.context_window - reserve_output_tokens
    return prompt_tokens <= headroom, prompt_tokens


def clamp_output_tokens(requested: int | None, spec: ModelSpec, ceiling: int) -> int:
    """Resolve the output cap: the tightest of request, config, and model."""
    candidates = [spec.max_output_tokens, ceiling]
    if requested is not None and requested > 0:
        candidates.append(requested)
    return max(1, min(candidates))
