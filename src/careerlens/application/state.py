"""Conversation state.

Five kinds of state exist in this system and they are deliberately kept apart:

======================  ===================================================
request state           `RequestBudget`, request id, trace context. Lives for
                        one HTTP request and is never persisted.
conversation state      Recent turns and the extracted profile. Bounded,
                        server-side, TTL'd.
workflow state          `WorkflowResult`, `AgentTrace`. Lives for one turn.
persistent user memory  Not implemented. See the note below.
retrieval context       `BuiltContext`. Rebuilt per turn from the index; never
                        carried forward, because a posting relevant to turn 3
                        is usually noise by turn 7.
======================  ===================================================

Conversation state is bounded three ways: turns per session, characters per
turn, and sessions per process. The prompt only ever receives the most recent
turns within a character budget (`retrieval.render_conversation`), so token cost
per turn is flat rather than growing with session length. That was the concrete
failure in the previous design: the whole transcript went into every prompt.

**Persistent user memory is deliberately absent.** It would mean storing resume
content -- personal data -- across sessions, which needs a retention policy, a
deletion path, and encryption at rest. None of that is built, so nothing is
stored. An in-memory store that quietly became durable would be the worse
outcome.

**This store is process-local**, which is correct for a single-replica
deployment and explicitly not correct for a horizontally scaled one. See
docs/architecture.md for what would change.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

from careerlens.llm.schemas.profile import ResumeProfile
from careerlens.observability import get_logger

log = get_logger(__name__)

#: Turns retained per session. Six exchanges is enough to resolve "the second
#: one" or "make it more concise" without carrying stale context forward.
MAX_TURNS = 6
#: Characters retained per stored message.
MAX_TURN_CHARS = 4_000
#: Sessions held in memory before the oldest is evicted.
MAX_SESSIONS = 1_000
#: Idle time after which a session is dropped.
SESSION_TTL_S = 60 * 60


@dataclass(slots=True)
class Turn:
    user: str
    assistant: str
    created_at: float = field(default_factory=time.time)


@dataclass(slots=True)
class Conversation:
    """One user's session."""

    session_id: str
    profile: ResumeProfile | None = None
    turns: deque[Turn] = field(default_factory=lambda: deque(maxlen=MAX_TURNS))
    #: Job ids surfaced to this session. Bounds what the letter tool may write
    #: about across turns, not just within one.
    visible_job_ids: set[str] = field(default_factory=set)
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append(
            Turn(user=user[:MAX_TURN_CHARS], assistant=assistant[:MAX_TURN_CHARS])
        )
        self.last_used_at = time.time()

    def history(self) -> list[tuple[str, str]]:
        return [(turn.user, turn.assistant) for turn in self.turns]

    def note_visible(self, job_ids: set[str] | frozenset[str]) -> None:
        self.visible_job_ids.update(job_ids)
        # Bound the set: a long session must not accumulate every id ever seen.
        if len(self.visible_job_ids) > 200:
            self.visible_job_ids = set(list(self.visible_job_ids)[-200:])

    def is_expired(self, ttl_s: float = SESSION_TTL_S) -> bool:
        """Whether this session has been idle longer than `ttl_s`.

        Takes the TTL as an argument rather than reading the module constant so
        that the store's configured value is authoritative. When it read the
        constant directly, a store constructed with a different TTL enforced it
        in one code path and ignored it in another -- meaning a shortened
        retention window silently did not apply on the read path.
        """
        return time.time() - self.last_used_at > ttl_s


class ConversationStore:
    """Bounded, TTL'd, thread-safe in-memory session store."""

    def __init__(
        self,
        *,
        max_sessions: int = MAX_SESSIONS,
        ttl_s: float = SESSION_TTL_S,
    ) -> None:
        self._sessions: OrderedDict[str, Conversation] = OrderedDict()
        self._max_sessions = max_sessions
        self._ttl_s = ttl_s
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> Conversation:
        with self._lock:
            self._evict_expired()
            conversation = self._sessions.get(session_id)
            if conversation is None or conversation.is_expired(self._ttl_s):
                conversation = Conversation(session_id=session_id)
                self._sessions[session_id] = conversation
            self._sessions.move_to_end(session_id)
            conversation.last_used_at = time.time()

            while len(self._sessions) > self._max_sessions:
                evicted, _ = self._sessions.popitem(last=False)
                log.info("session.evicted", reason="capacity", session_id=evicted)

            return conversation

    def get(self, session_id: str) -> Conversation | None:
        with self._lock:
            conversation = self._sessions.get(session_id)
            if conversation is not None and conversation.is_expired(self._ttl_s):
                del self._sessions[session_id]
                return None
            return conversation

    def drop(self, session_id: str) -> bool:
        """Delete a session. Backs `DELETE /v1/sessions/{id}`.

        Users must be able to remove their resume data on demand; without this
        the only way to do so is to restart the process.
        """
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _evict_expired(self) -> None:
        """Drop expired sessions. Called under the lock on every access."""
        expired = [
            session_id
            for session_id, conversation in self._sessions.items()
            if time.time() - conversation.last_used_at > self._ttl_s
        ]
        for session_id in expired:
            del self._sessions[session_id]
        if expired:
            log.info("session.evicted", reason="ttl", count=len(expired))

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "sessions": len(self._sessions),
                "with_profile": sum(
                    1 for c in self._sessions.values() if c.profile is not None
                ),
            }
