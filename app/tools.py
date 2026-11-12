from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .async_runtime import run_blocking
from .database import Database
from .rag import HybridRetriever


@dataclass
class ToolResult:
    name: str
    data: dict[str, Any]


class ToolScope:
    """A capability object, not a convention: unlisted tools cannot be invoked."""

    def __init__(self, service: "CustomerServiceTools", owner: str, allowed: set[str]) -> None:
        self._service = service
        self.owner = owner
        self._allowed = frozenset(allowed)

    @property
    def names(self) -> list[str]:
        return sorted(self._allowed)

    async def call(self, name: str, **kwargs: Any) -> ToolResult:
        if name not in self._allowed:
            raise PermissionError(f"{self.owner} is not allowed to call {name}")
        return await self._service.call(name, **kwargs)


class CustomerServiceTools:
    """Deterministic adapters; workers receive only narrowed ToolScope objects."""

    _ORDER_LLM_FIELDS = frozenset({
        "order_no", "product_no", "product_name", "quantity", "status", "total_amount", "refundable",
        "placed_at", "eta", "carrier", "tracking_no", "shipment_status", "last_location", "address",
    })
    _ORDER_PUBLIC_FIELDS = frozenset({
        "order_no", "status", "eta", "shipment_status", "last_location", "total_amount", "refundable",
        "product_no", "product_name", "quantity",
    })

    def __init__(self, database: Database | None = None, retriever: HybridRetriever | None = None) -> None:
        self.database = database or Database()
        self.retriever = retriever or HybridRetriever(self.database)
        self._registry: dict[str, Callable[..., Awaitable[ToolResult]]] = {
            "search_knowledge": self.search_knowledge,
            "query_knowledge_sql": self.query_knowledge_sql,
            "search_products": self.search_products,
            "list_owned_orders": self.list_owned_orders,
            "get_owned_order": self.get_owned_order,
            "prepare_refund": self.prepare_refund,
            "submit_refund": self.submit_refund,
            "open_handoff_ticket": self.open_handoff_ticket,
            "register_account_identity": self.register_account_identity,
            "verify_account_identity": self.verify_account_identity,
            "change_account_password": self.change_account_password,
            "get_account_info": self.get_account_info,
        }

    def names(self) -> list[str]:
        return sorted(self._registry)

    def scope(self, owner: str, *allowed: str) -> ToolScope:
        unknown = set(allowed) - set(self._registry)
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}")
        return ToolScope(self, owner, set(allowed))

    async def call(self, name: str, **kwargs: Any) -> ToolResult:
        if name not in self._registry:
            raise ValueError(f"unknown tool: {name}")
        return await self._registry[name](**kwargs)

    async def search_knowledge(self, query: str) -> ToolResult:
        return ToolResult("search_knowledge", await run_blocking(self.retriever.search, query))

    async def query_knowledge_sql(self, sql: str) -> ToolResult:
        """Run only a validated, read-only knowledge-document query."""
        try:
            result = await run_blocking(self.database.execute_knowledge_sql, sql)
        except ValueError as exc:
            return ToolResult("query_knowledge_sql", {"accepted": False, "reason": str(exc), "documents": []})
        return ToolResult("query_knowledge_sql", {"accepted": True, **result})

    async def search_products(self, query: str, profile: dict[str, Any] | None = None, limit: int = 5) -> ToolResult:
        """Expose a bounded, public catalogue to the recommendation worker."""
        safe_profile = json.dumps(profile or {}, ensure_ascii=False, sort_keys=True, default=str)[:1000]
        products = await run_blocking(self.database.search_products, query, safe_profile, limit)
        return ToolResult("search_products", {"products": products})

    async def list_owned_orders(self, customer_no: str) -> ToolResult:
        return ToolResult("list_owned_orders", await run_blocking(self.database.list_order_candidates_for_customer, customer_no))

    @staticmethod
    def _normalize_order(order: dict[str, Any]) -> dict[str, Any]:
        return {
            key: (float(value) if key == "total_amount" else bool(value) if key == "refundable" else value)
            for key, value in order.items()
        }

    @classmethod
    def _order_boundaries(cls, order: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Build every downstream data view immediately after an authorized query."""
        normalized = cls._normalize_order(order)
        return {
            "public_summary": {
                **{key: normalized[key] for key in cls._ORDER_PUBLIC_FIELDS},
                "owner_verified": True,
            },
            "private_workflow_data": {"db_order_id": normalized["id"]},
            "llm_context": {key: normalized[key] for key in cls._ORDER_LLM_FIELDS},
        }

    async def get_owned_order(self, order_no: str, customer_no: str) -> ToolResult:
        order = await run_blocking(self.database.get_order_for_customer, order_no, customer_no)
        if order is None:
            return ToolResult("get_owned_order", {"found": False, "order_no": order_no})
        return ToolResult("get_owned_order", {"found": True, **self._order_boundaries(order)})

    async def prepare_refund(self, db_order_id: int, customer_no: str) -> ToolResult:
        order = await run_blocking(self.database.get_order_by_id, db_order_id)
        if order is None or order["customer_no"] != customer_no:
            return ToolResult("prepare_refund", {"eligible": False, "reason": "订单不存在或无权操作"})
        eligible = bool(order["refundable"])
        return ToolResult("prepare_refund", {
            "eligible": eligible, "reason": "订单符合退款条件" if eligible else "订单当前不符合退款条件",
            "amount": float(order["total_amount"]), "status": order["status"],
            "private_workflow_data": {"customer_id": order["customer_id"]},
        })

    async def submit_refund(self, *, db_order_id: int, customer_id: int, amount: float, idempotency_key: str, reason: str) -> ToolResult:
        """Create a refund from the already verified data stored in a pending confirmation."""
        values = {
            "request_no": f"RF-{db_order_id}-{hashlib.sha256(idempotency_key.encode()).hexdigest()[:10]}",
            "order_id": db_order_id, "customer_id": customer_id, "reason": reason, "amount": amount,
        }
        created, replayed = await run_blocking(self.database.insert_idempotent, "refund_requests", values, "refund", idempotency_key)
        return ToolResult("submit_refund", {"submitted": True, "replayed": replayed, "request_no": created["request_no"], "status": created["status"], "amount": float(created["amount"])})

    async def open_handoff_ticket(self, *, customer_no: str, category: str, topic: str, order_no: str | None, idempotency_key: str) -> ToolResult:
        customer = await run_blocking(self.database.get_customer_by_no, customer_no)
        if customer is None:
            return ToolResult("open_handoff_ticket", {"created": False, "reason": "customer not found"})
        values = {
            "ticket_no": f"TK-{hashlib.sha256(idempotency_key.encode()).hexdigest()[:12]}",
            "customer_id": customer["id"], "category": category, "subject": f"人工客服：{topic.replace('_', ' ')}",
            "description": f"semantic_topic={topic}; order_no={order_no or 'unspecified'}", "priority": "normal",
        }
        created, replayed = await run_blocking(self.database.insert_idempotent, "support_tickets", values, "handoff", idempotency_key)
        return ToolResult("open_handoff_ticket", {"created": True, "replayed": replayed, "ticket_no": created["ticket_no"], "status": created["status"]})

    async def register_account_identity(self, *, user_id: str, customer_no: str, password: str) -> ToolResult:
        return ToolResult("register_account_identity", await run_blocking(self.database.register_account, user_id, customer_no, password))

    async def verify_account_identity(self, *, user_id: str, customer_no: str, password: str) -> ToolResult:
        return ToolResult("verify_account_identity", await run_blocking(self.database.verify_account_identity, user_id, customer_no, password))

    async def change_account_password(self, *, user_id: str, customer_no: str, current_password: str, new_password: str) -> ToolResult:
        return ToolResult("change_account_password", await run_blocking(self.database.change_account_password, user_id, customer_no, current_password, new_password))

    async def get_account_info(self, *, user_id: str, customer_no: str) -> ToolResult:
        return ToolResult("get_account_info", await run_blocking(self.database.get_account_info, user_id, customer_no))

    @staticmethod
    def redact_pii(message: str) -> str:
        message = re.sub(r"1\d{10}", "[PHONE_REDACTED]", message)
        return re.sub(r"[\w.+-]+@[\w.-]+", "[EMAIL_REDACTED]", message)
