from __future__ import annotations

import os
from typing import Protocol

from .deepseek_runtime import DeepSeekRuntime
from .pi_runtime import PiRuntime


class LLMRuntime(Protocol):
    @property
    def available(self) -> bool: ...
    async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str | None: ...


def build_llm_runtime() -> LLMRuntime:
    """Pi is the default agent harness when explicitly enabled; DeepSeek stays available as a direct fallback."""
    if os.getenv("LLM_BACKEND", "deepseek").lower() == "pi":
        return PiRuntime()
    return DeepSeekRuntime()
