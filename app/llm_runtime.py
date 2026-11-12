from __future__ import annotations

from typing import Protocol

from .deepseek_runtime import DeepSeekRuntime


class LLMRuntime(Protocol):
    @property
    def available(self) -> bool: ...
    async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str | None: ...


def build_llm_runtime() -> LLMRuntime:
    """Create the sole supported production LLM runtime."""
    return DeepSeekRuntime()
