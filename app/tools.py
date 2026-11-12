from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from .mcp_client import CustomerServiceMCPClient

if TYPE_CHECKING:
    from .database import Database


@dataclass
class ToolResult:
    name: str
    data: dict[str, Any]


class ToolScope:
    """A capability object: agents can invoke only named MCP-backed tools."""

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
    """MCP client facade; app.mcp_server owns every database and retrieval call."""

    def __init__(self, database: "Database | None" = None, client: CustomerServiceMCPClient | None = None) -> None:
        self.client = client or CustomerServiceMCPClient(getattr(database, "path", None), database_initialized=database is not None)
        self._registry: dict[str, Callable[..., Awaitable[ToolResult]]] = {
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

    async def aclose(self) -> None:
        await self.client.aclose()

    async def query_knowledge_sql(self, sql: str) -> ToolResult:
        return ToolResult("query_knowledge_sql", await self.client.call("query_knowledge_sql", sql=sql))

    async def search_knowledge(self, query: str, limit: int = 5) -> dict[str, Any]:
        return await self.client.call("search_knowledge", query=query, limit=limit)

    async def retrieval_status(self) -> dict[str, str]:
        return await self.client.call("retrieval_status")

    async def evaluate_retrieval(self, k: int = 5) -> dict[str, Any]:
        return await self.client.call("evaluate_retrieval", k=k)

    async def list_rows(self, table: str) -> list[dict[str, Any]]:
        return await self.client.call("list_rows", table=table)

    async def insert_idempotent(self, table: str, values: dict[str, Any], operation: str, idempotency_key: str) -> tuple[dict[str, Any], bool]:
        result = await self.client.call("insert_idempotent", table=table, values=values, operation=operation, idempotency_key=idempotency_key)
        return result["row"], bool(result["replayed"])

    async def get_order(self, order_no: str) -> dict[str, Any] | None:
        return await self.client.call("get_order", order_no=order_no)

    async def get_order_for_customer(self, order_no: str, customer_no: str) -> dict[str, Any] | None:
        return await self.client.call("get_order_for_customer", order_no=order_no, customer_no=customer_no)

    async def search_products(self, query: str, profile: dict[str, Any] | None = None, limit: int = 5) -> ToolResult:
        products = await self.client.call("search_products", query=query, profile=profile or {}, limit=limit)
        return ToolResult("search_products", {"products": products})

    async def list_owned_orders(self, customer_no: str) -> ToolResult:
        return ToolResult("list_owned_orders", await self.client.call("list_order_candidates_for_customer", customer_no=customer_no))

    async def get_owned_order(self, order_no: str, customer_no: str) -> ToolResult:
        return ToolResult("get_owned_order", await self.client.call("get_owned_order", order_no=order_no, customer_no=customer_no))

    async def prepare_refund(self, db_order_id: int, customer_no: str) -> ToolResult:
        return ToolResult("prepare_refund", await self.client.call("prepare_refund", db_order_id=db_order_id, customer_no=customer_no))

    async def submit_refund(self, *, db_order_id: int, customer_id: int, customer_no: str, amount: float, idempotency_key: str, reason: str) -> ToolResult:
        return ToolResult("submit_refund", await self.client.call("submit_refund", db_order_id=db_order_id, customer_id=customer_id, customer_no=customer_no, amount=amount, idempotency_key=idempotency_key, reason=reason))

    async def open_handoff_ticket(self, *, customer_no: str, category: str, topic: str, order_no: str | None, idempotency_key: str) -> ToolResult:
        return ToolResult("open_handoff_ticket", await self.client.call("open_handoff_ticket", customer_no=customer_no, category=category, topic=topic, order_no=order_no, idempotency_key=idempotency_key))

    async def register_account_identity(self, *, user_id: str, customer_no: str, password: str) -> ToolResult:
        return ToolResult("register_account_identity", await self.client.call("register_account", user_id=user_id, customer_no=customer_no, password=password))

    async def verify_account_identity(self, *, user_id: str, customer_no: str, password: str) -> ToolResult:
        return ToolResult("verify_account_identity", await self.client.call("verify_account_identity", user_id=user_id, customer_no=customer_no, password=password))

    async def change_account_password(self, *, user_id: str, customer_no: str, current_password: str, new_password: str) -> ToolResult:
        return ToolResult("change_account_password", await self.client.call("change_account_password", user_id=user_id, customer_no=customer_no, current_password=current_password, new_password=new_password))

    async def get_account_info(self, *, user_id: str, customer_no: str) -> ToolResult:
        return ToolResult("get_account_info", await self.client.call("get_account_info", user_id=user_id, customer_no=customer_no))

    @staticmethod
    def redact_pii(message: str) -> str:
        return re.sub(r"[\w.+-]+@[\w.-]+", "[EMAIL_REDACTED]", re.sub(r"1\d{10}", "[PHONE_REDACTED]", message))
