"""In-process cache for deterministic completions.

Only `temperature == 0` requests are cacheable, and the key covers every field
that can change the output (messages, model, tools, response format, stop
sequences, output cap). Anything that cannot change the output -- trace ids,
metadata -- is excluded, so two identical questions from one request share an
entry.

Scope and invalidation:

* **Process-local.** Restarting the service clears it. There is no shared cache
  because there is no second replica; adding Redis here would be infrastructure
  without a requirement.
* **Bounded.** LRU with a configured entry cap, so a long-running process cannot
  grow without limit.
* **Not personalised.** The cache key includes the full prompt, and prompts
  include resume-derived text. Two users therefore only share an entry if they
  submitted byte-identical input, which cannot leak one user's data to another.
  If this ever became a shared cache across processes, that reasoning would need
  revisiting -- see docs/security.md.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

from careerlens.llm.client import LLMRequest, LLMResponse


class CompletionCache:
    """Thread-safe bounded LRU over deterministic completions."""

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max(0, max_entries)
        self._entries: OrderedDict[str, LLMResponse] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self._max_entries > 0

    def get(self, request: LLMRequest) -> LLMResponse | None:
        if not self.enabled or not request.is_deterministic:
            return None
        key = request.cache_key()
        with self._lock:
            response = self._entries.get(key)
            if response is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
        # Flag the copy so callers and metrics can tell a hit from a real call,
        # and zero the latency: a cache hit did not take 900 ms.
        return response.model_copy(update={"cached": True, "latency_ms": 0.0})

    def put(self, request: LLMRequest, response: LLMResponse) -> None:
        if not self.enabled or not request.is_deterministic:
            return
        # Never cache a truncated or filtered result: replaying it would make a
        # transient failure permanent for the lifetime of the process.
        if response.truncated or not (response.text or response.tool_calls):
            return
        key = request.cache_key()
        with self._lock:
            self._entries[key] = response
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
