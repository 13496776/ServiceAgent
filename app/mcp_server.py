"""The sole owner of database and retrieval operations, exposed as MCP tools."""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from mcp.server.fastmcp import FastMCP

from .database import Database
from .evaluation import RetrievalEvaluator
from .rag import HybridRetriever


database = Database(initialize=os.getenv("MCP_DATABASE_INITIALIZED") != "1")
retriever = HybridRetriever(database)
mcp = FastMCP(
    "customer-service-data",
    instructions=(
        "This server owns customer-service data access. Tools validate their inputs and return structured data. "
        "Only query_knowledge_sql accepts model-proposed SQL, and it enforces a read-only grammar."
    ),
)

_ORDER_LLM_FIELDS = frozenset({
    "order_no", "product_no", "product_name", "quantity", "status", "total_amount", "refundable",
    "placed_at", "eta", "carrier", "tracking_no", "shipment_status", "last_location", "address",
})
_ORDER_PUBLIC_FIELDS = frozenset({
    "order_no", "status", "eta", "shipment_status", "last_location", "total_amount", "refundable",
    "product_no", "product_name", "quantity",
})


def _order_boundaries(order: dict[str, Any]) -> dict[str, dict[str, Any]]:
    normalized = {
        key: (float(value) if key == "total_amount" else bool(value) if key == "refundable" else value)
        for key, value in order.items()
    }
    return {
        "public_summary": {**{key: normalized[key] for key in _ORDER_PUBLIC_FIELDS}, "owner_verified": True},
        "private_workflow_data": {"db_order_id": normalized["id"]},
        "llm_context": {key: normalized[key] for key in _ORDER_LLM_FIELDS},
    }


@mcp.tool()
def list_rows(table: str) -> list[dict[str, Any]]:
    """List a supported table for an already authorized administrative request."""
    return database.list_rows(table)


@mcp.tool()
def insert_idempotent(table: str, values: dict[str, Any], operation: str, idempotency_key: str) -> dict[str, Any]:
    """Write an allowed entity with a caller-provided idempotency key."""
    row, replayed = database.insert_idempotent(table, values, operation, idempotency_key)
    return {"row": row, "replayed": replayed}


@mcp.tool()
def get_order(order_no: str) -> dict[str, Any] | None:
    """Read an order for an already authorized administrator."""
    return database.get_order(order_no)


@mcp.tool()
def get_order_for_customer(order_no: str, customer_no: str) -> dict[str, Any] | None:
    """Read one order only when it belongs to the authenticated customer."""
    return database.get_order_for_customer(order_no, customer_no)


@mcp.tool()
def get_owned_order(order_no: str, customer_no: str) -> dict[str, Any]:
    """Return privacy-separated order data only after owner verification."""
    order = database.get_order_for_customer(order_no, customer_no)
    if order is None:
        return {"found": False, "order_no": order_no}
    return {"found": True, **_order_boundaries(order)}


@mcp.tool()
def list_order_candidates_for_customer(customer_no: str) -> dict[str, Any]:
    return database.list_order_candidates_for_customer(customer_no)


@mcp.tool()
def get_order_by_id(order_id: int) -> dict[str, Any] | None:
    return database.get_order_by_id(order_id)


@mcp.tool()
def get_customer_by_no(customer_no: str) -> dict[str, Any] | None:
    return database.get_customer_by_no(customer_no)


@mcp.tool()
def prepare_refund(db_order_id: int, customer_no: str) -> dict[str, Any]:
    """Check refund eligibility for an order opaque ID and verified customer."""
    order = database.get_order_by_id(db_order_id)
    if order is None or order["customer_no"] != customer_no:
        return {"eligible": False, "reason": "订单不存在或无权操作"}
    return {
        "eligible": bool(order["refundable"]),
        "reason": "订单符合退款条件" if order["refundable"] else "订单当前不符合退款条件",
        "amount": float(order["total_amount"]),
        "status": order["status"],
        "private_workflow_data": {"customer_id": order["customer_id"]},
    }


@mcp.tool()
def submit_refund(
    db_order_id: int, customer_id: int, customer_no: str, amount: float, idempotency_key: str, reason: str,
) -> dict[str, Any]:
    """Create or replay an owned, eligible refund request using an idempotency key."""
    order = database.get_order_by_id(db_order_id)
    if (
        order is None
        or order["customer_no"] != customer_no
        or int(order["customer_id"]) != customer_id
        or not bool(order["refundable"])
        or float(order["total_amount"]) != float(amount)
    ):
        return {"submitted": False, "reason": "退款订单、客户或金额校验未通过"}
    request_no = f"RF-{db_order_id}-{hashlib.sha256(idempotency_key.encode()).hexdigest()[:10]}"
    row, replayed = database.insert_idempotent(
        "refund_requests",
        {"request_no": request_no, "order_id": db_order_id, "customer_id": customer_id, "reason": reason, "amount": amount},
        "refund",
        idempotency_key,
    )
    return {
        "submitted": True,
        "replayed": replayed,
        "request_no": row["request_no"],
        "status": row["status"],
        "amount": float(row["amount"]),
    }


@mcp.tool()
def open_handoff_ticket(
    customer_no: str, category: str, topic: str, order_no: str | None, idempotency_key: str,
) -> dict[str, Any]:
    """Create or replay a customer-owned human-support ticket."""
    customer = database.get_customer_by_no(customer_no)
    if customer is None:
        return {"created": False, "reason": "customer not found"}
    ticket_no = f"TK-{hashlib.sha256(idempotency_key.encode()).hexdigest()[:12]}"
    row, replayed = database.insert_idempotent(
        "support_tickets",
        {
            "ticket_no": ticket_no,
            "customer_id": customer["id"],
            "category": category,
            "subject": f"人工客服：{topic.replace('_', ' ')}",
            "description": f"semantic_topic={topic}; order_no={order_no or 'unspecified'}",
            "priority": "normal",
        },
        "handoff",
        idempotency_key,
    )
    return {"created": True, "replayed": replayed, "ticket_no": row["ticket_no"], "status": row["status"]}


@mcp.tool()
def query_knowledge_sql(sql: str) -> dict[str, Any]:
    """Execute a validated, read-only SQL query against active knowledge documents."""
    try:
        return {"accepted": True, **database.execute_knowledge_sql(sql)}
    except ValueError as exc:
        return {"accepted": False, "reason": str(exc), "documents": []}


@mcp.tool()
def search_knowledge(query: str, limit: int = 5) -> dict[str, Any]:
    """Run the server-owned hybrid retrieval used by the public search endpoint."""
    return retriever.search(query, max(1, min(limit, 20)))


@mcp.tool()
def retrieval_status() -> dict[str, str]:
    return retriever.backends


@mcp.tool()
def evaluate_retrieval(k: int = 5) -> dict[str, Any]:
    return RetrievalEvaluator(retriever).evaluate_default(min(max(k, 1), 20))


@mcp.tool()
def search_products(query: str, profile: dict[str, Any] | None = None, limit: int = 5) -> list[dict[str, Any]]:
    return database.search_products(query, json.dumps(profile or {}, ensure_ascii=False, sort_keys=True, default=str)[:1000], limit)


@mcp.tool()
def register_account(user_id: str, customer_no: str, password: str) -> dict[str, Any]:
    return database.register_account(user_id, customer_no, password)


@mcp.tool()
def verify_account_identity(user_id: str, customer_no: str, password: str) -> dict[str, Any]:
    return database.verify_account_identity(user_id, customer_no, password)


@mcp.tool()
def change_account_password(user_id: str, customer_no: str, current_password: str, new_password: str) -> dict[str, Any]:
    return database.change_account_password(user_id, customer_no, current_password, new_password)


@mcp.tool()
def get_account_info(user_id: str, customer_no: str) -> dict[str, Any]:
    return database.get_account_info(user_id, customer_no)


@mcp.tool()
def authenticate_account(user_id: str, password: str) -> dict[str, Any] | None:
    return database.authenticate_account(user_id, password)


@mcp.tool()
def session_principal(user_id: str, customer_no: str, session_version: int) -> dict[str, str] | None:
    return database.session_principal(user_id, customer_no, session_version)


@mcp.tool()
def get_user_profile(user_id: str) -> dict[str, Any]:
    return database.get_user_profile(user_id)


@mcp.tool()
def append_summary(session_id: str, summary: str) -> None:
    database.append_summary(session_id, summary)


@mcp.tool()
def latest_summary(session_id: str) -> str | None:
    return database.latest_summary(session_id)


@mcp.tool()
def clear_summary(session_id: str) -> None:
    database.clear_summary(session_id)


if __name__ == "__main__":
    mcp.run(transport="stdio")
