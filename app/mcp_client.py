"""Async MCP client used by the API and LangGraph application layer."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPToolError(RuntimeError):
    pass


class CustomerServiceMCPClient:
    """One lazy stdio session to the server that owns all data operations."""

    def __init__(self, database_path: str | None = None, *, database_initialized: bool = False) -> None:
        self.database_path = database_path or os.getenv("DATABASE_URL", "data/customer_service.db")
        self.database_initialized = database_initialized
        self._lock = asyncio.Lock()
        self._owner_loop: asyncio.AbstractEventLoop | None = None
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    async def _connect(self) -> ClientSession:
        loop = asyncio.get_running_loop()
        # A production ASGI server has one long-lived event loop. Tests and
        # reloaders can create a new loop after the old stdio transport closed.
        if self._owner_loop is not None and self._owner_loop is not loop:
            self._stack = None
            self._session = None
            self._lock = asyncio.Lock()
            self._owner_loop = None
        if self._session is not None:
            return self._session
        async with self._lock:
            if self._session is not None:
                return self._session
            env = dict(os.environ)
            env["DATABASE_URL"] = self.database_path
            if self.database_initialized:
                env["MCP_DATABASE_INITIALIZED"] = "1"
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "app.mcp_server"],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
            )
            stack = AsyncExitStack()
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            self._stack = stack
            self._session = session
            self._owner_loop = loop
            return session

    async def call(self, name: str, **arguments: Any) -> Any:
        session = await self._connect()
        result = await session.call_tool(name, arguments)
        if result.isError:
            detail = "".join(item.text for item in result.content if hasattr(item, "text"))
            raise MCPToolError(f"MCP tool {name} failed: {detail}")
        if result.structuredContent is not None:
            # FastMCP 1.x wraps a JSON-compatible tool return in `result`.
            content = result.structuredContent
            return content["result"] if set(content) == {"result"} else content
        text = "".join(item.text for item in result.content if hasattr(item, "text"))
        return json.loads(text) if text else None

    async def aclose(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None
        self._owner_loop = None
