from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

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

    def call(self, name: str, **kwargs: Any) -> ToolResult:
        if name not in self._allowed:
            raise PermissionError(f"{self.owner} is not allowed to call {name}")
        return self._service.call(name, **kwargs)


class CustomerServiceTools:
    """Deterministic adapters; workers receive only narrowed ToolScope objects."""

    def __init__(self, database: Database | None = None, retriever: HybridRetriever | None = None) -> None:
        self.database = database or Database()
        self.retriever = retriever or HybridRetriever(self.database)
        self._confirmation_secret = os.getenv("CONFIRMATION_TOKEN_SECRET", "development-only-change-me").encode()
        self._registry: dict[str, Callable[..., ToolResult]] = {
            "search_knowledge": self.search_knowledge,
            "list_owned_orders": self.list_owned_orders,
            "get_owned_order": self.get_owned_order,
            "prepare_refund": self.prepare_refund,
            "submit_refund": self.submit_refund,
            "open_handoff_ticket": self.open_handoff_ticket,
        }

    def names(self) -> list[str]:
        return sorted(self._registry)

    def scope(self, owner: str, *allowed: str) -> ToolScope:
        unknown = set(allowed) - set(self._registry)
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}")
        return ToolScope(self, owner, set(allowed))

    def call(self, name: str, **kwargs: Any) -> ToolResult:
        if name not in self._registry:
            raise ValueError(f"unknown tool: {name}")
        return self._registry[name](**kwargs)

    def search_knowledge(self, query: str) -> ToolResult:
        return ToolResult("search_knowledge", self.retriever.search(query))

    def list_owned_orders(self, customer_no: str) -> ToolResult:
        return ToolResult("list_owned_orders", self.database.list_order_candidates_for_customer(customer_no))

    def get_owned_order(self, order_no: str, customer_no: str) -> ToolResult:
        order = self.database.get_order_for_customer(order_no, customer_no)
        if order is None:
            return ToolResult("get_owned_order", {"found": False, "order_no": order_no})
        # The full order is deliberately scoped to the already-authorized order worker.
        # It is not copied into workflow state, the supervisor summary, or public traces.
        full_order = {key: (float(value) if key == "total_amount" else bool(value) if key == "refundable" else value) for key, value in order.items()}
        summary = {
            "order_no": full_order["order_no"], "db_order_id": full_order["id"],
            "customer_id": full_order["customer_id"], "status": full_order["status"], "eta": full_order["eta"],
            "shipment_status": full_order["shipment_status"], "last_location": full_order["last_location"],
            "total_amount": full_order["total_amount"], "refundable": full_order["refundable"],
            "product_no": full_order["product_no"], "product_name": full_order["product_name"],
            "quantity": full_order["quantity"],
            "owner_verified": True,
        }
        return ToolResult("get_owned_order", {"found": True, "owner_verified": True, "order": full_order, "summary": summary})

    def prepare_refund(self, db_order_id: int, customer_no: str) -> ToolResult:
        order = self.database.get_order_by_id(db_order_id)
        if order is None or order["customer_no"] != customer_no:
            return ToolResult("prepare_refund", {"eligible": False, "reason": "订单不存在或无权操作"})
        eligible = bool(order["refundable"])
        return ToolResult("prepare_refund", {
            "eligible": eligible, "reason": "订单符合退款条件" if eligible else "订单当前不符合退款条件",
            "db_order_id": order["id"], "customer_id": order["customer_id"],
            "amount": float(order["total_amount"]), "status": order["status"],
        })

    def issue_confirmation(self, *, session_id: str, user_id: str, db_order_id: int, customer_no: str, amount: float) -> str:
        payload = {"session_id": session_id, "user_id": user_id, "db_order_id": db_order_id,
                   "customer_no": customer_no, "amount": amount, "exp": int(time.time()) + 900}
        encoded = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
        signature = hmac.new(self._confirmation_secret, encoded.encode(), hashlib.sha256).hexdigest()
        return f"{encoded}.{signature}"

    def _verify_confirmation(self, token: str, *, session_id: str, user_id: str, db_order_id: int, customer_no: str) -> dict[str, Any]:
        try:
            encoded, supplied_signature = token.split(".", 1)
            expected_signature = hmac.new(self._confirmation_secret, encoded.encode(), hashlib.sha256).hexdigest()
            padded = encoded + "=" * (-len(encoded) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded).decode())
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            raise PermissionError("invalid confirmation token") from None
        expected = {"session_id": session_id, "user_id": user_id, "db_order_id": db_order_id, "customer_no": customer_no}
        valid = hmac.compare_digest(supplied_signature, expected_signature) and all(payload.get(key) == value for key, value in expected.items())
        if not valid or payload.get("exp", 0) < time.time():
            raise PermissionError("expired or mismatched confirmation token")
        return payload

    def submit_refund(self, *, session_id: str, user_id: str, customer_no: str, db_order_id: int, confirmation_token: str, idempotency_key: str, reason: str) -> ToolResult:
        confirmation = self._verify_confirmation(confirmation_token, session_id=session_id, user_id=user_id, db_order_id=db_order_id, customer_no=customer_no)
        prepared = self.prepare_refund(db_order_id, customer_no).data
        if not prepared.get("eligible"):
            return ToolResult("submit_refund", {"submitted": False, "reason": prepared["reason"]})
        values = {
            "request_no": f"RF-{db_order_id}-{hashlib.sha256(idempotency_key.encode()).hexdigest()[:10]}",
            "order_id": db_order_id, "customer_id": prepared["customer_id"], "reason": reason,
            "amount": confirmation["amount"],
        }
        created, replayed = self.database.insert_idempotent("refund_requests", values, "refund", idempotency_key)
        return ToolResult("submit_refund", {"submitted": True, "replayed": replayed, "request_no": created["request_no"], "status": created["status"], "amount": float(created["amount"])})

    def open_handoff_ticket(self, *, customer_no: str, session_id: str, message: str, idempotency_key: str) -> ToolResult:
        customer = self.database.get_customer_by_no(customer_no)
        if customer is None:
            return ToolResult("open_handoff_ticket", {"created": False, "reason": "customer not found"})
        values = {
            "ticket_no": f"TK-{hashlib.sha256(idempotency_key.encode()).hexdigest()[:12]}",
            "customer_id": customer["id"], "category": "human_handoff", "subject": "用户请求人工客服",
            "description": self._redact_pii(message)[:1000], "priority": "normal",
        }
        created, replayed = self.database.insert_idempotent("support_tickets", values, "handoff", idempotency_key)
        return ToolResult("open_handoff_ticket", {"created": True, "replayed": replayed, "ticket_no": created["ticket_no"], "status": created["status"]})

    @staticmethod
    def _redact_pii(message: str) -> str:
        message = re.sub(r"1\d{10}", "[PHONE_REDACTED]", message)
        return re.sub(r"[\w.+-]+@[\w.-]+", "[EMAIL_REDACTED]", message)
