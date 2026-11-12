from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from .agents import MultiAgentOrchestrator
from .auth import Principal, close_auth_service, current_principal, issue_access_token, require_admin
from .db_models import Customer, CustomerCreate, KnowledgeDocument, KnowledgeDocumentCreate, KnowledgeSearchResult, Order, OrderCreate, Product, ProductCreate, RefundCreate, RefundRequest, SupportTicket, TicketCreate
from .models import ChatRequest, ChatResponse, HealthResponse, LoginRequest, LoginResponse, SessionResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        await orchestrator.tools.aclose()
        await close_auth_service()
        memory = getattr(orchestrator.memory, "short_term", orchestrator.memory)
        close = getattr(memory, "aclose", None)
        if close is not None:
            await close()


app = FastAPI(lifespan=lifespan, title="Bounded Supervisor Multi-Agent Customer Service", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
orchestrator = MultiAgentOrchestrator()


@app.get("/")
async def root() -> dict[str, object]:
    return {
        "service": "Bounded Supervisor Multi-Agent Customer Service",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "chat": "/chat",
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


async def _idempotency_key(value: str = Header(..., alias="Idempotency-Key", min_length=8, max_length=200)) -> str:
    return value


@app.post("/auth/login", response_model=LoginResponse)
async def login(request: LoginRequest) -> LoginResponse:
    authenticated = await orchestrator.tools.client.call("authenticate_account", user_id=request.user_id, password=request.password)
    if not authenticated:
        raise HTTPException(status_code=401, detail="Invalid user ID or password")
    principal = Principal(
        user_id=authenticated["user_id"],
        customer_no=authenticated["customer_no"],
        role=authenticated["role"],
    )
    token, expires_at = issue_access_token(principal, int(authenticated["session_version"]))
    return LoginResponse(
        access_token=token,
        expires_at=expires_at,
        user_id=principal.user_id,
        customer_no=principal.customer_no or "",
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_available=orchestrator.llm.available,
        mode=getattr(orchestrator.llm, "name", "llm") if orchestrator.llm.available else "unconfigured",
    )


@app.get("/rag/status")
async def rag_status() -> dict[str, object]:
    return {"retrieval": await orchestrator.tools.retrieval_status(), "memory": orchestrator.memory.backend, "workflow": {"topology": "supervisor-worker-dag", "max_rounds": 3, "max_tokens": 128000}}


@app.get("/eval/retrieval")
async def evaluate_retrieval(k: int = 5) -> dict[str, object]:
    return await orchestrator.tools.evaluate_retrieval(min(max(k, 1), 20))


@app.get("/agents")
async def agents() -> dict[str, object]:
    return {
        "topology": "supervisor-worker-dag",
        "supervisor": "supervisor_llm",
        "agents": {name: {"tools": agent.tools.names, "system_prompt": agent.system_prompt} for name, agent in orchestrator.agents.items()},
        "tools": orchestrator.tools.names(),
        "max_rounds": 3,
        "max_tokens": 128000,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, principal: Principal = Depends(current_principal)) -> ChatResponse:
    if principal.role != "admin" and request.user_id != principal.user_id:
        raise HTTPException(status_code=403, detail="request user_id does not match authenticated principal")
    if not principal.customer_no:
        raise HTTPException(status_code=403, detail="a customer identity is required for chat")
    account_operation = request.account_operation.model_dump(exclude_none=True) if request.account_operation else None
    result = await orchestrator.chat(request.session_id, request.message, principal.user_id, principal.customer_no, account_operation)
    return ChatResponse(session_id=request.session_id, reply=result.reply, intent=result.intent, agent=result.agent, requires_confirmation=result.requires_confirmation, trace=result.trace, tool_calls=result.tool_calls, intent_confidence=result.intent_confidence, intent_candidates=result.intent_candidates, status=result.status, termination_reason=result.termination_reason, rounds=result.rounds, summary=result.summary)


@app.post("/intent/recognize")
async def recognize_intent(request: ChatRequest, _: Principal = Depends(current_principal)) -> dict[str, object]:
    decision = await orchestrator.intent_recognizer.recognize(request.message, await orchestrator.memory.get_task_state(request.session_id), orchestrator.llm)
    return {"intent": decision.intent, "confidence": decision.confidence, "candidates": decision.candidates, "entities": decision.entities, "signals": decision.signals}


@app.get("/sessions/{session_id}", response_model=SessionResponse)
async def session(session_id: str, principal: Principal = Depends(current_principal)) -> SessionResponse:
    messages = await orchestrator.memory.get(session_id)
    if not messages:
        raise HTTPException(status_code=404, detail="session not found")
    owner = await orchestrator.session_owner(session_id)
    if principal.role != "admin" and owner != principal.user_id:
        raise HTTPException(status_code=403, detail="session does not belong to authenticated principal")
    return SessionResponse(session_id=session_id, messages=messages)


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str, principal: Principal = Depends(current_principal)) -> dict[str, str]:
    owner = await orchestrator.session_owner(session_id)
    if owner and principal.role != "admin" and owner != principal.user_id:
        raise HTTPException(status_code=403, detail="session does not belong to authenticated principal")
    await orchestrator.memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/db/customers", response_model=list[Customer])
async def list_customers(_: Principal = Depends(require_admin)) -> list[Customer]:
    return [Customer.model_validate(row) for row in await orchestrator.tools.list_rows("customers")]


@app.post("/db/customers", response_model=Customer, status_code=201)
async def create_customer(request: CustomerCreate, key: str = Depends(_idempotency_key), _: Principal = Depends(require_admin)) -> Customer:
    try:
        row, _ = await orchestrator.tools.insert_idempotent("customers", request.model_dump(), "create_customer", key)
        return Customer.model_validate(row)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"无法创建客户：{exc}") from exc


@app.get("/db/products", response_model=list[Product])
async def list_products(_: Principal = Depends(require_admin)) -> list[Product]:
    return [Product.model_validate(row) for row in await orchestrator.tools.list_rows("products")]


@app.post("/db/products", response_model=Product, status_code=201)
async def create_product(request: ProductCreate, key: str = Depends(_idempotency_key), _: Principal = Depends(require_admin)) -> Product:
    try:
        row, _ = await orchestrator.tools.insert_idempotent("products", request.model_dump(), "create_product", key)
        return Product.model_validate(row)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"无法创建产品：{exc}") from exc


@app.get("/db/orders", response_model=list[Order])
async def list_orders(_: Principal = Depends(require_admin)) -> list[Order]:
    return [Order.model_validate(row) for row in await orchestrator.tools.list_rows("orders")]


@app.get("/db/orders/{order_no}")
async def get_order(order_no: str, principal: Principal = Depends(current_principal)) -> dict[str, object]:
    order = await orchestrator.tools.get_order(order_no) if principal.role == "admin" else await orchestrator.tools.get_order_for_customer(order_no, principal.customer_no or "")
    if not order:
        raise HTTPException(status_code=404, detail="order not found")
    if principal.role != "admin":
        # Never expose customer contacts or delivery address through a customer read endpoint.
        order = {key: value for key, value in order.items() if key not in {"address", "customer_no"}}
    return order


@app.post("/db/orders", response_model=Order, status_code=201)
async def create_order(request: OrderCreate, key: str = Depends(_idempotency_key), _: Principal = Depends(require_admin)) -> Order:
    try:
        values = request.model_dump()
        values["refundable"] = request.status == "已签收"
        row, _ = await orchestrator.tools.insert_idempotent("orders", values, "create_order", key)
        return Order.model_validate(row)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"无法创建订单：{exc}") from exc


@app.post("/db/refunds", response_model=RefundRequest, status_code=201)
async def create_refund(request: RefundCreate, key: str = Depends(_idempotency_key), _: Principal = Depends(require_admin)) -> RefundRequest:
    """Admin repair endpoint. Customer refunds must use the confirmed workflow, not this endpoint."""
    try:
        values = request.model_dump()
        values["request_no"] = f"RF-admin-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
        row, _ = await orchestrator.tools.insert_idempotent("refund_requests", values, "admin_create_refund", key)
        return RefundRequest.model_validate(row)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"无法创建退款申请：{exc}") from exc


@app.get("/db/knowledge/search", response_model=list[KnowledgeSearchResult])
async def search_knowledge(q: str, limit: int = 5, _: Principal = Depends(current_principal)) -> list[KnowledgeSearchResult]:
    if not q.strip():
        raise HTTPException(status_code=400, detail="q 不能为空")
    result = await orchestrator.tools.search_knowledge(q, min(max(limit, 1), 20))
    rows = [
        {**row, "score": int(row.get("rerank_score", row.get("rrf_score", row.get("vector_score", 0.0))))}
        for row in result["documents"]
    ]
    return [KnowledgeSearchResult.model_validate(row) for row in rows]


@app.get("/db/knowledge", response_model=list[KnowledgeDocument])
async def list_knowledge(_: Principal = Depends(require_admin)) -> list[KnowledgeDocument]:
    return [KnowledgeDocument.model_validate(row) for row in await orchestrator.tools.list_rows("knowledge_documents")]


@app.post("/db/knowledge", response_model=KnowledgeDocument, status_code=201)
async def create_knowledge(request: KnowledgeDocumentCreate, key: str = Depends(_idempotency_key), _: Principal = Depends(require_admin)) -> KnowledgeDocument:
    try:
        row, _ = await orchestrator.tools.insert_idempotent("knowledge_documents", request.model_dump(), "create_knowledge", key)
        return KnowledgeDocument.model_validate(row)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"无法创建知识文档：{exc}") from exc


@app.get("/db/tickets", response_model=list[SupportTicket])
async def list_tickets(_: Principal = Depends(require_admin)) -> list[SupportTicket]:
    return [SupportTicket.model_validate(row) for row in await orchestrator.tools.list_rows("support_tickets")]


@app.post("/db/tickets", response_model=SupportTicket, status_code=201)
async def create_ticket(request: TicketCreate, key: str = Depends(_idempotency_key), _: Principal = Depends(require_admin)) -> SupportTicket:
    try:
        values = request.model_dump()
        values["ticket_no"] = f"TK-admin-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
        row, _ = await orchestrator.tools.insert_idempotent("support_tickets", values, "create_ticket", key)
        return SupportTicket.model_validate(row)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"无法创建工单：{exc}") from exc
