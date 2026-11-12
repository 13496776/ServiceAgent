import json
import uuid

import httpx
import pytest

from app.main import app
from app.agents import AccountAgent, HandoffAgent, KnowledgeAgent, MultiAgentOrchestrator, OrderAgent, ProductRecommendationAgent, RefundAgent, WorkflowState
from app.database import Database
from app.intent import FusionIntentRecognizer
from app.memory import ConversationMemory, LayeredMemory
from app.tools import CustomerServiceTools


CUSTOMER_HEADERS = {"Authorization": "Bearer demo-customer-token"}
ADMIN_HEADERS = {"Authorization": "Bearer demo-admin-token"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client


@pytest.mark.anyio
async def test_supervisor_catalog_and_role_capabilities(client) -> None:
    assert (await client.get("/health")).status_code == 200
    catalog = (await client.get("/agents")).json()
    assert catalog["topology"] == "supervisor-worker-dag"
    assert catalog["max_rounds"] == 3
    assert catalog["max_tokens"] == 128000
    agents = catalog["agents"]
    assert agents["knowledge_agent"]["tools"] == ["query_knowledge_sql"]
    assert agents["recommendation_agent"]["tools"] == ["search_products"]
    assert agents["order_agent"]["tools"] == ["get_owned_order", "list_owned_orders"]
    assert agents["refund_agent"]["tools"] == ["prepare_refund", "submit_refund"]
    assert agents["account_agent"]["tools"] == ["change_account_password", "get_account_info", "register_account_identity", "verify_account_identity"]
    assert all(agent["system_prompt"] for agent in agents.values())


@pytest.mark.anyio
async def test_knowledge_agent_generates_a_read_only_sql_query_before_answering(tmp_path) -> None:
    class SQLPlanningLLM:
        available = True

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str:
            if "Generate one read-only SQLite query" in system_prompt:
                return json.dumps({
                    "sql": "SELECT doc_no, title, category, content FROM knowledge_documents "
                    "WHERE active = 1 AND (content LIKE '%退款%' OR keywords LIKE '%退款%') "
                    "ORDER BY updated_at DESC LIMIT 3"
                })
            return "已签收订单在符合条件时可以提交退款申请。[KB-REFUND-001]"

    tools = CustomerServiceTools(database=Database(str(tmp_path / "knowledge.db")))
    agent = KnowledgeAgent(tools.scope("knowledge_agent", "query_knowledge_sql"), SQLPlanningLLM(), tools)
    report = await agent.run(WorkflowState(
        session_id="knowledge-sql", user_id="demo-user", customer_no="CUST-001",
        message="退款规则是什么", intent="knowledge", intent_confidence=1.0,
    ))

    assert report.evidence == [{"doc_no": "KB-REFUND-001", "title": "退款规则"}]
    assert "[KB-REFUND-001]" in report.answer
    tool_call = report.tool_calls[0]
    assert tool_call["name"] == "query_knowledge_sql"
    assert "content LIKE '%退款%'" in tool_call["arguments"]["proposed_sql"]
    assert tool_call["result"]["accepted"] is True
    assert tool_call["result"]["executed_sql"].endswith("LIMIT ?")


@pytest.mark.anyio
async def test_knowledge_sql_tool_rejects_writes_and_agent_falls_back_to_safe_query(tmp_path) -> None:
    class UnsafeSQLLLM:
        available = True

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str | None:
            if "Generate one read-only SQLite query" in system_prompt:
                return json.dumps({"sql": "DELETE FROM knowledge_documents"})
            return None

    tools = CustomerServiceTools(database=Database(str(tmp_path / "knowledge-safe.db")))
    rejected = await tools.query_knowledge_sql("DELETE FROM knowledge_documents")
    assert rejected.data["accepted"] is False

    agent = KnowledgeAgent(tools.scope("knowledge_agent", "query_knowledge_sql"), UnsafeSQLLLM(), tools)
    report = await agent.run(WorkflowState(
        session_id="knowledge-safe", user_id="demo-user", customer_no="CUST-001",
        message="退款规则", intent="knowledge", intent_confidence=1.0,
    ))

    assert report.evidence
    assert "fallback_after_rejection" in report.summary
    assert (await tools.query_knowledge_sql(
        "SELECT doc_no, title, category, content FROM knowledge_documents WHERE active = 1 LIMIT 5"
    )).data["documents"]


@pytest.mark.anyio
async def test_policy_question_routes_to_knowledge_agent_and_uses_sql_tool(tmp_path) -> None:
    class NoLLM:
        available = False

        async def answer(self, *args: object, **kwargs: object) -> None:
            return None

    orchestrator = MultiAgentOrchestrator(
        tools=CustomerServiceTools(database=Database(str(tmp_path / "knowledge-route.db"))),
        llm=NoLLM(),
    )
    result = await orchestrator.chat("knowledge-route", "退款规则是什么？", "demo-user", "CUST-001")

    assert result.intent == "knowledge"
    assert result.agent == "knowledge_agent"
    assert result.tool_calls[0]["name"] == "query_knowledge_sql"
    assert result.tool_calls[0]["result"]["accepted"] is True
    assert result.summary["evidence"]


@pytest.mark.anyio
async def test_product_recommendation_returns_multiple_catalogue_products_and_asks_for_feedback(client) -> None:
    response = await client.post(
        "/chat", headers=CUSTOMER_HEADERS,
        json={"session_id": "flow-recommendation", "message": "帮我推荐一下暖水袋"},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["intent"] == "product_recommendation"
    assert body["agent"] == "recommendation_agent"
    assert {"WARM-001", "WARM-002", "WARM-003"} <= set(body["summary"]["facts"]["recommended_product_nos"])
    assert body["tool_calls"][0]["name"] == "search_products"
    assert "规格与特点" in body["reply"]
    assert "容量：1.5 L" in body["reply"]

    generic = await client.post(
        "/chat", headers=CUSTOMER_HEADERS,
        json={"session_id": "flow-generic-recommendation", "message": "给我推荐商品"},
    )
    generic_body = generic.json()
    assert generic_body["agent"] == "recommendation_agent"
    assert {"WARM-001", "WARM-002", "WARM-003"} <= set(generic_body["summary"]["facts"]["recommended_product_nos"])
    assert "您期望的使用场景" not in generic_body["reply"]

    dissatisfied = await client.post(
        "/chat", headers=CUSTOMER_HEADERS,
        json={"session_id": "flow-recommendation", "message": "我不喜欢这些，换一些"},
    )
    assert dissatisfied.json()["agent"] == "recommendation_agent"
    assert "使用场景" in dissatisfied.json()["reply"]


@pytest.mark.anyio
async def test_order_flow_uses_supervisor_and_owned_tool(client) -> None:
    response = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-order", "message": "帮我查订单1001的物流"})
    body = response.json()
    assert response.status_code == 200
    assert body["agent"] == "order_agent"
    assert body["rounds"] == 1
    assert "运输中" in body["reply"]
    assert body["tool_calls"][0]["name"] == "get_owned_order"
    assert "db_order_id" not in body["tool_calls"][0]["result"]
    assert "customer_id" not in body["tool_calls"][0]["result"]
    assert any("supervisor -> order_agent" in item for item in body["trace"])
    assert (await client.get("/sessions/flow-order", headers=CUSTOMER_HEADERS)).status_code == 200


@pytest.mark.anyio
async def test_verified_owner_can_receive_full_order_without_broadcasting_it_to_trace(client) -> None:
    full = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-order-full", "message": "显示订单1001的完整订单信息"})
    body = full.json()
    assert full.status_code == 200
    assert "智能客服服务" in body["reply"]
    assert "上海市浦东新区" in body["reply"]
    # The public execution trace contains only the worker summary, not the full address-bearing order object.
    assert "address" not in str(body["tool_calls"])
    assert "上海市浦东新区" not in str(body["tool_calls"])

    product = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-order-product", "message": "订单1001购买的是什么"})
    assert "智能客服服务" in product.json()["reply"]

    quantity = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-order-quantity", "message": "订单1001购买数量是多少"})
    assert "购买数量为 1 件" in quantity.json()["reply"]


@pytest.mark.anyio
async def test_refund_confirmation_is_a_closed_idempotent_workflow(client) -> None:
    first = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-refund", "message": "订单1002可以退款吗"})
    assert first.status_code == 200
    assert first.json()["requires_confirmation"] is True
    assert first.json()["termination_reason"] == "needs_confirmation"
    assert first.json()["rounds"] == 2

    confirmed = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-refund", "message": "确认"})
    body = confirmed.json()
    assert confirmed.status_code == 200
    assert body["status"] == "finish"
    assert any(call["name"] == "submit_refund" for call in body["tool_calls"])
    assert "退款申请已提交" in body["reply"]


@pytest.mark.anyio
async def test_explicit_exit_and_handoff(client) -> None:
    exit_response = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-exit", "message": "exit"})
    assert exit_response.json()["termination_reason"] == "explicit_exit"

    handoff = await client.post("/chat", headers=CUSTOMER_HEADERS, json={"session_id": "flow-handoff", "message": "我要人工客服"})
    assert handoff.status_code == 200
    assert handoff.json()["agent"] == "handoff_agent"
    assert any(call["name"] == "open_handoff_ticket" for call in handoff.json()["tool_calls"])


@pytest.mark.anyio
async def test_write_api_needs_auth_and_idempotency(client) -> None:
    payload = {"doc_no": f"KB-{uuid.uuid4().hex[:8]}", "title": "临时规则", "category": "测试", "content": "测试内容"}
    assert (await client.post("/db/knowledge", json=payload)).status_code == 401
    key = f"test-key-{uuid.uuid4()}"
    headers = {**ADMIN_HEADERS, "Idempotency-Key": key}
    first = await client.post("/db/knowledge", headers=headers, json=payload)
    second = await client.post("/db/knowledge", headers=headers, json=payload)
    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["id"] == second.json()["id"]


@pytest.mark.anyio
async def test_password_login_closes_the_account_lifecycle_and_password_change_revokes_old_tokens(client) -> None:
    registered = await client.post(
        "/chat",
        headers=CUSTOMER_HEADERS,
        json={
            "session_id": "password-enrollment",
            "message": "请帮我注册账户身份",
            "account_operation": {"password": "AccountPass123"},
        },
    )
    assert registered.status_code == 200
    assert registered.json()["agent"] == "account_agent"

    login = await client.post("/auth/login", json={"user_id": "demo-user", "password": "AccountPass123"})
    assert login.status_code == 200
    first_token = login.json()["access_token"]
    session_headers = {"Authorization": f"Bearer {first_token}"}
    assert (await client.post("/chat", headers=session_headers, json={"session_id": "password-session", "message": "查看我的账户信息"})).status_code == 200

    changed = await client.post(
        "/chat",
        headers=session_headers,
        json={
            "session_id": "password-change",
            "message": "我要修改密码",
            "account_operation": {"current_password": "AccountPass123", "new_password": "NewAccountPass456"},
        },
    )
    assert changed.status_code == 200
    assert changed.json()["summary"]["facts"]["password_changed"] is True

    assert (await client.post("/intent/recognize", headers=session_headers, json={"session_id": "password-session", "message": "账户信息"})).status_code == 401
    assert (await client.post("/auth/login", json={"user_id": "demo-user", "password": "AccountPass123"})).status_code == 401
    new_login = await client.post("/auth/login", json={"user_id": "demo-user", "password": "NewAccountPass456"})
    assert new_login.status_code == 200
    assert new_login.json()["access_token"] != first_token


@pytest.mark.anyio
async def test_rag_and_admin_data_access(client) -> None:
    assert (await client.get("/db/orders", headers=CUSTOMER_HEADERS)).status_code == 403
    order = await client.get("/db/orders/1001", headers=CUSTOMER_HEADERS)
    assert order.status_code == 200
    assert "address" not in order.json()
    assert order.json()["quantity"] == 1
    knowledge = await client.get("/db/knowledge/search", headers=CUSTOMER_HEADERS, params={"q": "退款政策"})
    assert knowledge.status_code == 200
    assert knowledge.json()[0]["doc_no"] == "KB-REFUND-001"
    evaluation = await client.get("/eval/retrieval", params={"k": 3})
    assert evaluation.status_code == 200
    assert evaluation.json()["case_count"] == 7
    assert evaluation.json()["metrics"] == {"recall_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0}


def test_owned_order_query_filters_by_order_and_authenticated_customer_in_sql(tmp_path) -> None:
    class NoUnscopedOrderLookup(Database):
        def get_order(self, order_no: str) -> dict[str, object] | None:
            raise AssertionError("owned-order lookup must not call the unscoped get_order method")

    database = NoUnscopedOrderLookup(str(tmp_path / "orders.db"))
    owned = database.get_order_for_customer("1001", "CUST-001")
    assert owned is not None
    assert owned["order_no"] == "1001"
    assert database.get_order_for_customer("1001", "CUST-OTHER") is None


@pytest.mark.anyio
async def test_owned_order_tool_creates_public_private_and_llm_boundaries_at_query_time(tmp_path) -> None:
    tools = CustomerServiceTools(database=Database(str(tmp_path / "orders.db")))

    result = (await tools.get_owned_order("1001", "CUST-001")).data

    assert set(result) == {"found", "public_summary", "private_workflow_data", "llm_context"}
    assert result["public_summary"]["order_no"] == "1001"
    assert "address" not in result["public_summary"]
    assert "customer_id" not in result["public_summary"]
    assert result["private_workflow_data"] == {"db_order_id": 1}
    assert result["llm_context"]["address"] == "上海市浦东新区"
    assert "customer_no" not in result["llm_context"]
    assert "id" not in result["llm_context"]


@pytest.mark.anyio
async def test_submit_refund_uses_the_prepared_values_without_a_second_order_lookup(tmp_path) -> None:
    class NoSecondOrderLookup(Database):
        def get_order_by_id(self, order_id: int) -> dict[str, object] | None:
            raise AssertionError("refund submission must not query the order again")

    database = NoSecondOrderLookup(str(tmp_path / "orders.db"))
    owned = database.get_order_for_customer("1002", "CUST-001")
    assert owned is not None
    result = (await CustomerServiceTools(database=database).submit_refund(
        db_order_id=int(owned["id"]),
        customer_id=int(owned["customer_id"]),
        amount=float(owned["total_amount"]),
        idempotency_key="prepared-refund-1002",
        reason="用户通过客服会话申请退款",
    )).data

    assert result["submitted"] is True


@pytest.mark.anyio
async def test_refund_agent_uses_a_structured_llm_confirmation_before_submitting(tmp_path) -> None:
    class ConfirmationLLM:
        available = True

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str:
            self.calls.append((system_prompt, message))
            return '{"action":"confirm","reply":"可以，提交退款。"}'

    database = Database(str(tmp_path / "refund-agent.db"))
    order = database.get_order_for_customer("1002", "CUST-001")
    assert order is not None
    tools = CustomerServiceTools(database=database)
    llm = ConfirmationLLM()
    agent = RefundAgent(tools.scope("refund_agent", "prepare_refund", "submit_refund"), llm, tools)
    state = WorkflowState(
        session_id="refund-llm", user_id="demo-user", customer_no="CUST-001",
        message="可以，帮我提交吧", intent="refund", intent_confidence=1.0,
        facts={"order_no": "1002"},
        pending_confirmation={
            "db_order_id": order["id"], "customer_id": order["customer_id"], "amount": float(order["total_amount"]),
            "idempotency_key": "refund-llm-1002", "reason": "用户通过客服会话申请退款",
        },
    )

    report = (await agent.run(state))

    assert report.status == "finish"
    assert report.tool_calls[0]["name"] == "submit_refund"
    assert json.loads(llm.calls[0][1])["user_message"] == "可以，帮我提交吧"


@pytest.mark.anyio
async def test_handoff_agent_deduplicates_semantically_equivalent_llm_extractions(tmp_path) -> None:
    class HandoffLLM:
        available = True

        async def answer(self, *args: object, **kwargs: object) -> str:
            return '{"category":"order","topic":"delivery_tracking","order_no":"1001"}'

    tools = CustomerServiceTools(database=Database(str(tmp_path / "handoff.db")))
    agent = HandoffAgent(tools.scope("handoff_agent", "open_handoff_ticket"), HandoffLLM(), tools)
    first = (await agent.run(WorkflowState(
        session_id="handoff-a", user_id="demo-user", customer_no="CUST-001",
        message="订单1001物流两天没有更新，请转人工。", intent="human_handoff", intent_confidence=1.0,
    )))
    second = (await agent.run(WorkflowState(
        session_id="handoff-b", user_id="demo-user", customer_no="CUST-001",
        message="请人工客服帮我看看订单1001为什么物流停滞。", intent="human_handoff", intent_confidence=1.0,
    )))

    assert first.facts["ticket_no"] == second.facts["ticket_no"]
    assert second.tool_calls[0]["result"]["replayed"] is True


@pytest.mark.anyio
async def test_order_agent_gives_authorized_database_context_to_llm_and_validates_its_output(tmp_path) -> None:
    class OrderAnswerLLM:
        available = True

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str:
            self.calls.append((system_prompt, message))
            return '{"answer":"订单正在运输中，最新位置是上海转运中心。","used_fields":["shipment_status","last_location"]}'

    database = Database(str(tmp_path / "orders.db"))
    tools = CustomerServiceTools(database=database)
    llm = OrderAnswerLLM()
    agent = OrderAgent(tools.scope("order_agent", "list_owned_orders", "get_owned_order"), llm, tools)
    state = WorkflowState(
        session_id="order-llm", user_id="demo-user", customer_no="CUST-001",
        message="请用一句话说明订单1001目前在哪里", intent="order_tracking", intent_confidence=1.0,
        entities={"order_no": "1001"},
    )

    report = (await agent.run(state))

    assert report.answer == "订单正在运输中，最新位置是上海转运中心。"
    context = json.loads(llm.calls[0][1])
    assert context["user_intent"] == "order_tracking"
    assert context["user_message"] == state.message
    assert context["authorized_order"]["order_no"] == "1001"
    assert "customer_no" not in context["authorized_order"]
    assert "address" not in str(report.tool_calls)


@pytest.mark.anyio
async def test_order_agent_uses_the_only_owned_order_when_order_number_is_omitted(tmp_path) -> None:
    class NoLLM:
        available = False

        async def answer(self, *args: object, **kwargs: object) -> None:
            return None

    database = Database(str(tmp_path / "single-order.db"))
    with database.connection() as conn:
        conn.execute("DELETE FROM orders WHERE order_no=?", ("1002",))
    tools = CustomerServiceTools(database=database)
    agent = OrderAgent(tools.scope("order_agent", "list_owned_orders", "get_owned_order"), NoLLM(), tools)
    state = WorkflowState(
        session_id="single-order", user_id="demo-user", customer_no="CUST-001",
        message="查看当前物流的位置", intent="order_tracking", intent_confidence=1.0,
    )

    report = (await agent.run(state))

    assert "上海转运中心" in report.answer
    assert [call["name"] for call in report.tool_calls] == ["list_owned_orders", "get_owned_order"]


@pytest.mark.anyio
async def test_order_agent_requests_an_order_number_only_when_owned_orders_are_ambiguous(tmp_path) -> None:
    class NoLLM:
        available = False

        async def answer(self, *args: object, **kwargs: object) -> None:
            return None

    database = Database(str(tmp_path / "multiple-orders.db"))
    tools = CustomerServiceTools(database=database)
    agent = OrderAgent(tools.scope("order_agent", "list_owned_orders", "get_owned_order"), NoLLM(), tools)
    state = WorkflowState(
        session_id="multiple-orders", user_id="demo-user", customer_no="CUST-001",
        message="查看当前物流的位置", intent="order_tracking", intent_confidence=1.0,
    )

    report = (await agent.run(state))

    assert "2 笔订单" in report.answer
    assert [call["name"] for call in report.tool_calls] == ["list_owned_orders"]


@pytest.mark.anyio
async def test_intent_recognizer_uses_a_valid_llm_result_without_evaluating_rules() -> None:
    class IntentLLM:
        available = True

        async def answer(self, *args: object, **kwargs: object) -> str:
            return '{"intent":"order_tracking","order_no":"1001"}'

    decision = (await FusionIntentRecognizer().recognize("查看订单1001的物流", llm=IntentLLM()))

    assert decision.intent == "order_tracking"
    assert decision.entities["order_no"] == "1001"
    assert decision.signals["llm"] == 1.0


@pytest.mark.anyio
async def test_intent_recognizer_uses_rules_when_llm_is_unavailable() -> None:
    class UnavailableLLM:
        available = False

    decision = (await FusionIntentRecognizer().recognize("查看订单1001的物流", llm=UnavailableLLM()))

    assert decision.intent == "order_tracking"
    assert decision.entities["order_no"] == "1001"
    assert "llm" not in decision.signals


@pytest.mark.anyio
async def test_layered_memory_slides_the_short_window_and_appends_summary_batches(tmp_path) -> None:
    class SummaryLLM:
        available = True

        def __init__(self) -> None:
            self.calls: list[str] = []

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str:
            self.calls.append(message)
            return f"摘要-{len(self.calls)}"

    database = Database(str(tmp_path / "memory.db"))
    short_term = ConversationMemory()
    llm = SummaryLLM()
    memory = LayeredMemory(short_term, database, max_recent_messages=2, llm=llm)

    (await memory.add("memory-session", "user", "第一条：我要查询订单1001的物流"))
    (await memory.add("memory-session", "assistant", "第二条：正在查询"))
    (await memory.add("memory-session", "user", "第三条：请告诉我最新位置"))
    (await memory.add("memory-session", "assistant", "第四条：物流在上海转运中心"))

    assert [item["content"] for item in (await memory.get("memory-session"))] == ["第三条：请告诉我最新位置", "第四条：物流在上海转运中心"]
    assert [item["content"] for item in (await short_term.get("memory-session"))] == ["第三条：请告诉我最新位置", "第四条：物流在上海转运中心"]
    assert llm.calls == ["user: 第一条：我要查询订单1001的物流", "assistant: 第二条：正在查询"]
    assert database.latest_summary("memory-session") == "摘要-1\n\n摘要-2"
    with database.connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS count FROM memory_summaries WHERE session_id=?", ("memory-session",)).fetchone()["count"] == 1


@pytest.mark.anyio
async def test_layered_memory_keeps_complete_expired_message_when_llm_is_unavailable(tmp_path) -> None:
    message = "订单1001物流长时间没有更新，需要人工协助处理。" + "补充信息。" * 30
    database = Database(str(tmp_path / "memory-fallback.db"))
    memory = LayeredMemory(ConversationMemory(), database, max_recent_messages=1)

    (await memory.add("memory-fallback", "user", message))
    (await memory.add("memory-fallback", "assistant", "已收到"))

    assert database.latest_summary("memory-fallback") == f"user: {message}"

    (await memory.clear("memory-fallback"))
    assert database.latest_summary("memory-fallback") is None


@pytest.mark.anyio
async def test_account_agent_registers_verifies_changes_password_and_keeps_secrets_out_of_traces(tmp_path) -> None:
    class NoLLM:
        available = False

        async def answer(self, *args: object, **kwargs: object) -> None:
            return None

    tools = CustomerServiceTools(database=Database(str(tmp_path / "account.db")))
    agent = AccountAgent(
        tools.scope("account_agent", "register_account_identity", "verify_account_identity", "change_account_password", "get_account_info"),
        NoLLM(),
        tools,
    )

    async def run(message: str, operation: dict[str, str] | None = None) -> object:
        return (await agent.run(WorkflowState(
            session_id="account-session", user_id="demo-user", customer_no="CUST-001",
            message=message, intent="account", intent_confidence=1.0, account_operation=operation,
        )))

    registered = (await run("请帮我注册账户身份", {"password": "AccountPass123"}))
    assert registered.facts["account_registered"] is True
    assert "AccountPass123" not in str(registered.tool_calls)

    verified = (await run("请验证我的身份", {"password": "AccountPass123"}))
    assert verified.facts["identity_verified"] is True
    changed = (await run("我要修改密码", {"current_password": "AccountPass123", "new_password": "NewAccountPass456"}))
    assert changed.facts["password_changed"] is True
    assert "NewAccountPass456" not in str(changed.tool_calls)
    assert (await run("请验证我的身份", {"password": "AccountPass123"})).facts["identity_verified"] is False
    assert (await run("请验证我的身份", {"password": "NewAccountPass456"})).facts["identity_verified"] is True

    info = (await run("查看我的账户信息"))
    assert info.facts["account_found"] is True
    profile = info.tool_calls[0]["result"]["profile"]
    assert profile["phone"] == "138****0000"
    assert profile["email"] == "d***@example.com"


@pytest.mark.anyio
async def test_account_request_is_routed_to_account_agent_without_persisting_password(tmp_path) -> None:
    class NoLLM:
        available = False

        async def answer(self, *args: object, **kwargs: object) -> None:
            return None

    memory = ConversationMemory()
    orchestrator = MultiAgentOrchestrator(memory=memory, tools=CustomerServiceTools(database=Database(str(tmp_path / "account-route.db"))), llm=NoLLM())

    result = (await orchestrator.chat(
        "account-route", "我要注册账户", "demo-user", "CUST-001",
        {"password": "AccountPass123"},
    ))

    assert result.agent == "account_agent"
    assert result.status == "finish"
    saved = (await memory.get_task_state("account-route"))["workflow_state"]
    assert "AccountPass123" not in saved


@pytest.mark.anyio
async def test_ambiguous_recommendation_uses_sanitized_profile_and_llm_is_limited_to_catalogue(tmp_path) -> None:
    class ProductLLM:
        available = True

        def __init__(self) -> None:
            self.requests: list[str] = []

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str:
            self.requests.append(message)
            if "catalogue" in message:
                return '{"recommendations":[{"product_no":"WARM-002","recommendation_reason":"目录说明其可拆洗绒布套适合办公室或通勤使用"}],"follow_up_question":null}'
            return '{"worker":"recommendation_agent","reason":"product request"}'

    database = Database(str(tmp_path / "recommendation.db"))
    database.upsert_user_profile("profile-user", {"preferred_scene": "办公室通勤", "phone": "13800000000"})
    tools = CustomerServiceTools(database=database)
    llm = ProductLLM()
    agent = ProductRecommendationAgent(tools.scope("recommendation_agent", "search_products"), llm, tools)
    report = (await agent.run(WorkflowState(
        session_id="profile-recommendation", user_id="profile-user", customer_no="CUST-001",
        message="给我推荐商品", intent="product_recommendation", intent_confidence=1.0,
        user_profile={"preferred_scene": "办公室通勤"},
    )))

    assert report.facts["recommended_product_nos"] == ["WARM-002"]
    assert "可拆洗绒布暖水袋" in report.answer
    assert "规格与特点" in report.answer
    assert "13800000000" not in "".join(llm.requests)
    assert report.tool_calls[0]["name"] == "search_products"


@pytest.mark.anyio
async def test_account_agent_uses_llm_for_tool_selection_without_sending_passwords(tmp_path) -> None:
    class AccountActionLLM:
        available = True

        def __init__(self) -> None:
            self.messages: list[str] = []

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> str:
            self.messages.append(message)
            return '{"tool":"change_account_password"}'

    database = Database(str(tmp_path / "account-llm.db"))
    assert database.register_account("demo-user", "CUST-001", "AccountPass123")["registered"] is True
    tools = CustomerServiceTools(database=database)
    llm = AccountActionLLM()
    agent = AccountAgent(
        tools.scope("account_agent", "register_account_identity", "verify_account_identity", "change_account_password", "get_account_info"),
        llm,
        tools,
    )

    report = (await agent.run(WorkflowState(
        session_id="account-llm", user_id="demo-user", customer_no="CUST-001",
        message="请帮我更新登录密码", intent="account", intent_confidence=1.0,
        account_operation={"current_password": "AccountPass123", "new_password": "NewAccountPass456"},
    )))

    assert report.facts["password_changed"] is True
    assert report.tool_calls[0]["name"] == "change_account_password"
    assert "AccountPass123" not in llm.messages[0]
    assert "NewAccountPass456" not in llm.messages[0]


@pytest.mark.anyio
async def test_durable_conversation_summary_is_available_to_supervisor() -> None:
    class ContextMemory:
        def __init__(self) -> None:
            self.task_state: dict[str, dict[str, str]] = {}

        async def add(self, session_id: str, role: str, content: str) -> None:
            pass

        async def get_task_state(self, session_id: str) -> dict[str, str]:
            return self.task_state.get(session_id, {})

        async def set_task_state(self, session_id: str, state: dict[str, str]) -> None:
            self.task_state[session_id] = state

        async def context(self, session_id: str, user_id: str) -> dict[str, object]:
            return {
                "summary": "较早对话：用户咨询过退款流程，联系电话为13800000000。",
                "profile": {
                    "preferred_language": "中文",
                    "contact_phone": "13800000000",
                    "notification_preferences": {"channel": "app"},
                },
            }

    class RecordingLLM:
        available = False

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        async def answer(self, system_prompt: str, message: str, history: list[dict[str, str]], max_tokens: int = 128000) -> None:
            self.calls.append((system_prompt, message))
            return None

    llm = RecordingLLM()
    orchestrator = MultiAgentOrchestrator(memory=ContextMemory(), llm=llm)
    (await orchestrator.chat("summary-test", "退款政策是什么？", "demo-user", "CUST-001"))

    supervisor_view = json.loads(llm.calls[0][1])
    assert supervisor_view["conversation_summary"] == "较早对话：用户咨询过退款流程，联系电话为[REDACTED]。"
    assert supervisor_view["user_profile"] == {
        "preferred_language": "中文",
        "notification_preferences": {"channel": "app"},
    }


@pytest.mark.anyio
async def test_langgraph_routes_each_worker_through_validator(tmp_path) -> None:
    class NoLLM:
        available = False

        async def answer(self, *args: object, **kwargs: object) -> None:
            return None

    orchestrator = MultiAgentOrchestrator(
        tools=CustomerServiceTools(database=Database(str(tmp_path / "graph.db"))),
        llm=NoLLM(),
    )
    graph = orchestrator.graph.get_graph()
    nodes = set(graph.nodes)
    workers = {"knowledge_agent", "recommendation_agent", "order_agent", "refund_agent", "account_agent", "handoff_agent"}
    assert {"entry", "supervisor", "validator", "finish", *workers} <= nodes

    edges = {(edge.source, edge.target) for edge in graph.edges}
    assert {("supervisor", worker) for worker in workers} <= edges
    assert {(worker, "validator") for worker in workers} <= edges
    assert not any(source in workers and target in workers for source, target in edges)

    result = (await orchestrator.chat("langgraph-order", "帮我查订单1001的物流", "demo-user", "CUST-001"))
    assert result.agent == "order_agent"
    assert "supervisor -> order_agent" in result.trace
    assert "validator accepted -> finish" in result.trace
