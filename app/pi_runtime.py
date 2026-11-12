from __future__ import annotations

import json
import os
import shutil
import asyncio
from dataclasses import dataclass


@dataclass
class PiRuntime:
    """Optional Pi CLI bridge.

    Pi is intentionally an external runtime. The API remains runnable without it,
    while production can set PI_ENABLED=1 and PI_COMMAND to a configured Pi binary.
    """

    enabled: bool = os.getenv("PI_ENABLED", "0").lower() in {"1", "true", "yes"}
    command: str = os.getenv("PI_COMMAND", "/home/110/u110005/.pi/agent/bin/pi")
    timeout_seconds: int = int(os.getenv("PI_TIMEOUT_SECONDS", "30"))
    name: str = "pi-agent"

    @property
    def available(self) -> bool:
        return self.enabled and shutil.which(self.command) is not None

    async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str | None:
        if not self.available:
            return None
        prompt = {
            "system": system_prompt,
            "history": history,
            "message": message,
            "max_tokens": max_tokens,
        }
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                self.command, "-p", json.dumps(prompt, ensure_ascii=False), "--mode", "json",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(process.communicate(), self.timeout_seconds)
        except (OSError, asyncio.TimeoutError):
            if process is not None and process.returncode is None:
                process.kill()
                await process.communicate()
            return None
        except asyncio.CancelledError:
            if process is not None and process.returncode is None:
                process.kill()
                await process.communicate()
            raise
        if process.returncode != 0:
            return None
        output = stdout.decode("utf-8", errors="replace").strip()
        if not output:
            return None
        try:
            payload = json.loads(output)
            if isinstance(payload, dict):
                for key in ("text", "message", "content", "response"):
                    if isinstance(payload.get(key), str) and payload[key].strip():
                        return payload[key].strip()
        except json.JSONDecodeError:
            pass
        return output
