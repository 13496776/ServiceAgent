from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
from typing import TYPE_CHECKING, Protocol

from .database import Database

if TYPE_CHECKING:
    from .llm_runtime import LLMRuntime


class MemoryStore(Protocol):
    backend: str

    def add(self, session_id: str, role: str, content: str) -> None: ...
    def get(self, session_id: str) -> list[dict[str, str]]: ...
    def trim_to(self, session_id: str, max_messages: int) -> None: ...
    def clear(self, session_id: str) -> None: ...
    def get_task_state(self, session_id: str) -> dict[str, str]: ...
    def set_task_state(self, session_id: str, state: dict[str, str]) -> None: ...


@dataclass
class ConversationMemory:
    """Small in-memory memory store; replace with Redis/Postgres in production."""

    _sessions: dict[str, list[dict[str, str]]] = field(default_factory=lambda: defaultdict(list))
    _task_states: dict[str, dict[str, str]] = field(default_factory=dict)
    backend: str = "memory"

    def add(self, session_id: str, role: str, content: str) -> None:
        self._sessions[session_id].append({"role": role, "content": content})

    def get(self, session_id: str) -> list[dict[str, str]]:
        return list(self._sessions.get(session_id, []))

    def trim_to(self, session_id: str, max_messages: int) -> None:
        self._sessions[session_id] = self._sessions.get(session_id, [])[-max_messages:]

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._task_states.pop(session_id, None)

    def get_task_state(self, session_id: str) -> dict[str, str]:
        return dict(self._task_states.get(session_id, {}))

    def set_task_state(self, session_id: str, state: dict[str, str]) -> None:
        self._task_states[session_id] = dict(state)


class RedisConversationMemory:
    """Redis-backed short-term memory; uses one JSON entry per chat message."""

    backend = "redis"

    def __init__(self, url: str, ttl_seconds: int) -> None:
        import redis  # optional dependency, loaded only when Redis is configured

        self.client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=1)
        self.client.ping()
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"customer-agent:session:{session_id}"

    def add(self, session_id: str, role: str, content: str) -> None:
        key = self._key(session_id)
        self.client.rpush(key, json.dumps({"role": role, "content": content}, ensure_ascii=False))
        self.client.expire(key, self.ttl_seconds)

    def get(self, session_id: str) -> list[dict[str, str]]:
        return [json.loads(item) for item in self.client.lrange(self._key(session_id), 0, -1)]

    def trim_to(self, session_id: str, max_messages: int) -> None:
        self.client.ltrim(self._key(session_id), -max_messages, -1)

    def clear(self, session_id: str) -> None:
        self.client.delete(self._key(session_id), f"customer-agent:task:{session_id}")

    def get_task_state(self, session_id: str) -> dict[str, str]:
        return dict(self.client.hgetall(f"customer-agent:task:{session_id}"))

    def set_task_state(self, session_id: str, state: dict[str, str]) -> None:
        key = f"customer-agent:task:{session_id}"
        if state:
            self.client.hset(key, mapping=state)
            self.client.expire(key, self.ttl_seconds)


class LayeredMemory:
    """Short-term dialogue + task state + durable profile and summaries."""

    backend = "layered"

    _SUMMARY_PROMPT = (
        "Summarize this expired batch of a customer-service conversation for future routing. "
        "Keep concrete user requests, provided identifiers, unresolved questions, confirmed decisions, "
        "and important constraints. Omit greetings and repetition. Do not invent facts. "
        "Return concise plain text only."
    )

    def __init__(self, short_term: MemoryStore, database: Database, max_recent_messages: int = 12, llm: "LLMRuntime | None" = None) -> None:
        self.short_term = short_term
        self.database = database
        self.max_recent_messages = max_recent_messages
        self.llm = llm

    def _summarize_batch(self, messages: list[dict[str, str]]) -> str:
        transcript = "\n".join(f"{item['role']}: {item['content']}" for item in messages)
        if self.llm and self.llm.available:
            summary = self.llm.answer(self._SUMMARY_PROMPT, transcript, [], max_tokens=600)
            if summary:
                return summary
        # Preserve the complete expired message while an LLM is unavailable;
        # unlike a character-prefix fallback, this cannot cut a statement in half.
        return transcript

    def add(self, session_id: str, role: str, content: str) -> None:
        self.short_term.add(session_id, role, content)
        messages = self.short_term.get(session_id)
        if len(messages) > self.max_recent_messages:
            expired = messages[:-self.max_recent_messages]
            summary = self._summarize_batch(expired)
            if summary:
                self.database.append_summary(session_id, summary)
            self.short_term.trim_to(session_id, self.max_recent_messages)

    def get(self, session_id: str) -> list[dict[str, str]]:
        return self.short_term.get(session_id)[-self.max_recent_messages:]

    def clear(self, session_id: str) -> None:
        self.short_term.clear(session_id)
        self.database.clear_summary(session_id)

    def get_task_state(self, session_id: str) -> dict[str, str]:
        return self.short_term.get_task_state(session_id)

    def set_task_state(self, session_id: str, state: dict[str, str]) -> None:
        self.short_term.set_task_state(session_id, state)

    def context(self, session_id: str, user_id: str) -> dict[str, object]:
        return {"recent_messages": self.get(session_id), "task_state": self.get_task_state(session_id), "profile": self.database.get_user_profile(user_id), "summary": self.database.latest_summary(session_id)}


def build_memory(database: Database | None = None, llm: "LLMRuntime | None" = None) -> MemoryStore:
    """Prefer Redis when configured and reachable; never fail service startup if it is down."""
    url = os.getenv("REDIS_URL", "").strip()
    if url:
        try:
            short_term: MemoryStore = RedisConversationMemory(url, int(os.getenv("REDIS_SESSION_TTL_SECONDS", "86400")))
            return LayeredMemory(short_term, database, llm=llm) if database else short_term
        except Exception:
            pass
    short_term = ConversationMemory()
    return LayeredMemory(short_term, database, llm=llm) if database else short_term
