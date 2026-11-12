from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import asyncio
import json
import os
from typing import TYPE_CHECKING, Any, Protocol

from .mcp_client import CustomerServiceMCPClient

if TYPE_CHECKING:
    from .llm_runtime import LLMRuntime


class MemoryStore(Protocol):
    backend: str

    async def add(self, session_id: str, role: str, content: str) -> None: ...
    async def get(self, session_id: str) -> list[dict[str, str]]: ...
    async def trim_to(self, session_id: str, max_messages: int) -> None: ...
    async def clear(self, session_id: str) -> None: ...
    async def get_task_state(self, session_id: str) -> dict[str, str]: ...
    async def set_task_state(self, session_id: str, state: dict[str, str]) -> None: ...


@dataclass
class ConversationMemory:
    """Small in-memory memory store; replace with Redis/Postgres in production."""

    _sessions: dict[str, list[dict[str, str]]] = field(default_factory=lambda: defaultdict(list))
    _task_states: dict[str, dict[str, str]] = field(default_factory=dict)
    backend: str = "memory"

    async def add(self, session_id: str, role: str, content: str) -> None:
        self._sessions[session_id].append({"role": role, "content": content})

    async def get(self, session_id: str) -> list[dict[str, str]]:
        return list(self._sessions.get(session_id, []))

    async def trim_to(self, session_id: str, max_messages: int) -> None:
        self._sessions[session_id] = self._sessions.get(session_id, [])[-max_messages:]

    async def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._task_states.pop(session_id, None)

    async def get_task_state(self, session_id: str) -> dict[str, str]:
        return dict(self._task_states.get(session_id, {}))

    async def set_task_state(self, session_id: str, state: dict[str, str]) -> None:
        self._task_states[session_id] = dict(state)


class RedisConversationMemory:
    """Redis-backed short-term memory; uses one JSON entry per chat message."""

    backend = "redis"

    def __init__(self, url: str, ttl_seconds: int) -> None:
        from redis.asyncio import Redis

        self.client = Redis.from_url(url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=1)
        self._initialization_lock = asyncio.Lock()
        self._initialized = False
        self._fallback: ConversationMemory | None = None
        self.ttl_seconds = ttl_seconds

    async def _initialize(self) -> None:
        if self._initialized:
            return
        async with self._initialization_lock:
            if self._initialized:
                return
            from redis.exceptions import RedisError

            try:
                await self.client.ping()
            except (RedisError, OSError):
                await self.client.aclose()
                self._fallback = ConversationMemory()
                self.backend = "memory"
            self._initialized = True

    async def aclose(self) -> None:
        await self.client.aclose()

    @staticmethod
    def _key(session_id: str) -> str:
        return f"customer-agent:session:{session_id}"

    async def add(self, session_id: str, role: str, content: str) -> None:
        await self._initialize()
        if self._fallback is not None:
            return await self._fallback.add(session_id, role, content)
        key = self._key(session_id)
        await self.client.rpush(key, json.dumps({"role": role, "content": content}, ensure_ascii=False))
        await self.client.expire(key, self.ttl_seconds)

    async def get(self, session_id: str) -> list[dict[str, str]]:
        await self._initialize()
        if self._fallback is not None:
            return await self._fallback.get(session_id)
        return [json.loads(item) for item in await self.client.lrange(self._key(session_id), 0, -1)]

    async def trim_to(self, session_id: str, max_messages: int) -> None:
        await self._initialize()
        if self._fallback is not None:
            return await self._fallback.trim_to(session_id, max_messages)
        await self.client.ltrim(self._key(session_id), -max_messages, -1)

    async def clear(self, session_id: str) -> None:
        await self._initialize()
        if self._fallback is not None:
            return await self._fallback.clear(session_id)
        await self.client.delete(self._key(session_id), f"customer-agent:task:{session_id}")

    async def get_task_state(self, session_id: str) -> dict[str, str]:
        await self._initialize()
        if self._fallback is not None:
            return await self._fallback.get_task_state(session_id)
        return dict(await self.client.hgetall(f"customer-agent:task:{session_id}"))

    async def set_task_state(self, session_id: str, state: dict[str, str]) -> None:
        await self._initialize()
        if self._fallback is not None:
            return await self._fallback.set_task_state(session_id, state)
        key = f"customer-agent:task:{session_id}"
        if state:
            await self.client.hset(key, mapping=state)
            await self.client.expire(key, self.ttl_seconds)


class LayeredMemory:
    """Short-term dialogue + task state + durable profile and summaries."""

    backend = "layered"

    _SUMMARY_PROMPT = (
        "Summarize this expired batch of a customer-service conversation for future routing. "
        "Keep concrete user requests, provided identifiers, unresolved questions, confirmed decisions, "
        "and important constraints. Omit greetings and repetition. Do not invent facts. "
        "Return concise plain text only."
    )

    def __init__(self, short_term: MemoryStore, service: CustomerServiceMCPClient | Any, max_recent_messages: int = 12, llm: "LLMRuntime | None" = None) -> None:
        self.short_term = short_term
        self.service = service if hasattr(service, "call") else CustomerServiceMCPClient(service.path, database_initialized=True)
        self.max_recent_messages = max_recent_messages
        self.llm = llm

    async def _summarize_batch(self, messages: list[dict[str, str]]) -> str:
        transcript = "\n".join(f"{item['role']}: {item['content']}" for item in messages)
        if self.llm and self.llm.available:
            summary = await self.llm.answer(self._SUMMARY_PROMPT, transcript, [], max_tokens=600)
            if summary:
                return summary
        # Preserve the complete expired message while an LLM is unavailable;
        # unlike a character-prefix fallback, this cannot cut a statement in half.
        return transcript

    async def add(self, session_id: str, role: str, content: str) -> None:
        await self.short_term.add(session_id, role, content)
        messages = await self.short_term.get(session_id)
        if len(messages) > self.max_recent_messages:
            expired = messages[:-self.max_recent_messages]
            summary = await self._summarize_batch(expired)
            if summary:
                await self.service.call("append_summary", session_id=session_id, summary=summary)
            await self.short_term.trim_to(session_id, self.max_recent_messages)

    async def get(self, session_id: str) -> list[dict[str, str]]:
        return (await self.short_term.get(session_id))[-self.max_recent_messages:]

    async def clear(self, session_id: str) -> None:
        await self.short_term.clear(session_id)
        await self.service.call("clear_summary", session_id=session_id)

    async def get_task_state(self, session_id: str) -> dict[str, str]:
        return await self.short_term.get_task_state(session_id)

    async def set_task_state(self, session_id: str, state: dict[str, str]) -> None:
        await self.short_term.set_task_state(session_id, state)

    async def context(self, session_id: str, user_id: str) -> dict[str, object]:
        return {
            "recent_messages": await self.get(session_id),
            "task_state": await self.get_task_state(session_id),
            "profile": await self.service.call("get_user_profile", user_id=user_id),
            "summary": await self.service.call("latest_summary", session_id=session_id),
        }


def build_memory(service: CustomerServiceMCPClient | None = None, llm: "LLMRuntime | None" = None) -> MemoryStore:
    """Prefer Redis when configured and reachable; never fail service startup if it is down."""
    url = os.getenv("REDIS_URL", "").strip()
    if url:
        try:
            short_term: MemoryStore = RedisConversationMemory(url, int(os.getenv("REDIS_SESSION_TTL_SECONDS", "86400")))
            return LayeredMemory(short_term, service, llm=llm) if service else short_term
        except Exception:
            pass
    short_term = ConversationMemory()
    return LayeredMemory(short_term, service, llm=llm) if service else short_term
