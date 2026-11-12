from __future__ import annotations

import os
from dataclasses import dataclass

import httpx


@dataclass
class DeepSeekRuntime:
    """DeepSeek OpenAI-compatible runtime with a fixed V4 Flash model."""

    MODEL = "deepseek-v4-flash"
    DEFAULT_BASE_URL = "https://api.deepseek.com"

    api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    base_url: str = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    timeout_seconds: int = int(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60"))
    name: str = "deepseek-v4-flash"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str | None:
        if not self.available:
            return None
        messages = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": message}]
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json={"model": self.MODEL, "messages": messages, "temperature": 0.2, "max_tokens": max_tokens, "stream": False},
                    timeout=self.timeout_seconds,
                )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            return content.strip() if isinstance(content, str) and content.strip() else None
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
            return None
