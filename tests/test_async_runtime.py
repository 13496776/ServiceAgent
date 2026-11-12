"""Concurrency regressions for the HTTP -> graph -> adapter async boundaries."""
import asyncio
import json
import threading
from unittest.mock import AsyncMock

import httpx
import pytest

from app import main
from app.agents import MultiAgentOrchestrator
from app.database import Database
from app.deepseek_runtime import DeepSeekRuntime
from app.memory import RedisConversationMemory
from app.pi_runtime import PiRuntime
from app.tools import CustomerServiceTools


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_model_request_uses_async_transport_and_propagates_cancellation(monkeypatch):
    entered = asyncio.Event()

    async def handler(request):
        assert json.loads(request.content)["model"] == DeepSeekRuntime.MODEL
        entered.set()
        await asyncio.Event().wait()

    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=httpx.MockTransport(handler), **kw))
    task = asyncio.create_task(DeepSeekRuntime(api_key="test").answer("system", "hello", []))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.anyio
async def test_graph_allows_other_sessions_while_model_waits(tmp_path):
    entered, release = asyncio.Event(), asyncio.Event()

    class Model:
        available = True

        async def answer(self, system_prompt, message, history, max_tokens=128000):
            if "slow-session" in message:
                entered.set()
                await release.wait()
            return None

    orchestrator = MultiAgentOrchestrator(
        tools=CustomerServiceTools(Database(str(tmp_path / "graph.db"))), llm=Model(),
    )
    slow = asyncio.create_task(orchestrator.chat("slow-session", "slow-session 查询订单1001物流", "demo-user", "CUST-001"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        fast = await asyncio.wait_for(orchestrator.chat("fast-session", "查询订单1001物流", "demo-user", "CUST-001"), 2)
        assert fast.agent == "order_agent"
        assert not slow.done()
    finally:
        release.set()
        await slow


@pytest.mark.anyio
async def test_slow_sqlite_adapter_does_not_block_health(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = main.database.list_rows

    def slow_rows(table):
        entered.set()
        assert release.wait(3)
        return original(table)

    monkeypatch.setattr(main.database, "list_rows", slow_rows)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        slow = asyncio.create_task(client.get("/db/orders", headers={"Authorization": "Bearer demo-admin-token"}))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            response = await asyncio.wait_for(client.get("/health"), 1)
            assert response.json()["status"] == "ok"
            assert not slow.done()
        finally:
            release.set()
            assert (await slow).status_code == 200


@pytest.mark.anyio
async def test_same_session_turns_are_serialized(tmp_path):
    orchestrator = MultiAgentOrchestrator(tools=CustomerServiceTools(Database(str(tmp_path / "serial.db"))))
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def turn(session_id, message, *args):
        calls.append(message)
        if message == "first":
            entered.set()
            await release.wait()
        return message

    orchestrator._chat = turn
    first = asyncio.create_task(orchestrator.chat("same", "first", "u", "c"))
    await entered.wait()
    second = asyncio.create_task(orchestrator.chat("same", "second", "u", "c"))
    try:
        await asyncio.sleep(0)
        assert calls == ["first"]
    finally:
        release.set()
        assert await asyncio.gather(first, second) == ["first", "second"]
    assert calls == ["first", "second"]


@pytest.mark.anyio
async def test_redis_connection_failure_falls_back_without_blocking(monkeypatch):
    from redis.exceptions import ConnectionError
    client = AsyncMock()
    client.ping.side_effect = ConnectionError("offline")
    monkeypatch.setattr("redis.asyncio.Redis.from_url", lambda *args, **kwargs: client)
    memory = RedisConversationMemory("redis://localhost:6379/0", 60)
    await memory.add("s", "user", "hello")
    assert await memory.get("s") == [{"role": "user", "content": "hello"}]
    assert memory.backend == "memory"
    client.aclose.assert_awaited_once()


@pytest.mark.anyio
async def test_pi_timeout_reaps_process(monkeypatch):
    process = AsyncMock()
    process.returncode = None
    process.kill = lambda: setattr(process, "returncode", -9)
    process.communicate.side_effect = [asyncio.TimeoutError(), (b"", b"")]
    monkeypatch.setattr("shutil.which", lambda command: command)
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await PiRuntime(enabled=True, command="pi-test").answer("system", "hello", []) is None
    assert process.returncode == -9
    assert process.communicate.await_count == 2


@pytest.mark.anyio
async def test_model_success_and_http_failure(monkeypatch):
    async def handler(request):
        if json.loads(request.content)["messages"][-1]["content"] == "fail":
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": " answer "}}]})

    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=httpx.MockTransport(handler), **kw))
    model = DeepSeekRuntime(api_key="test")
    assert await model.answer("system", "hello", []) == "answer"
    assert await model.answer("system", "fail", []) is None


@pytest.mark.anyio
async def test_redis_operations_use_async_client(monkeypatch):
    client = AsyncMock()
    client.lrange.return_value = [json.dumps({"role": "user", "content": "hello"})]
    client.hgetall.return_value = {"intent": "order_tracking"}
    monkeypatch.setattr("redis.asyncio.Redis.from_url", lambda *args, **kwargs: client)
    memory = RedisConversationMemory("redis://localhost:6379/0", 60)
    await memory.add("s", "user", "hello")
    assert await memory.get("s") == [{"role": "user", "content": "hello"}]
    await memory.set_task_state("s", {"intent": "order_tracking"})
    assert await memory.get_task_state("s") == {"intent": "order_tracking"}
    await memory.trim_to("s", 2)
    await memory.clear("s")
    await memory.aclose()
    client.ping.assert_awaited_once()
    client.rpush.assert_awaited_once()
    client.hset.assert_awaited_once()
    client.ltrim.assert_awaited_once()
    client.delete.assert_awaited_once()
    client.aclose.assert_awaited_once()


@pytest.mark.anyio
async def test_pi_cancellation_reaps_process(monkeypatch):
    entered = asyncio.Event()
    process = AsyncMock()
    process.returncode = None
    process.kill = lambda: setattr(process, "returncode", -9)

    async def communicate():
        if process.returncode is None:
            entered.set()
            await asyncio.Event().wait()
        return b"", b""

    process.communicate.side_effect = communicate
    monkeypatch.setattr("shutil.which", lambda command: command)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    task = asyncio.create_task(PiRuntime(enabled=True, command="pi-test").answer("system", "hello", []))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.returncode == -9
    assert process.communicate.await_count == 2
