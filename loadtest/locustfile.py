"""Locust scenarios for the customer-service Agent API.

Run against an isolated database.  Refund submission and handoff creation are
disabled by default; set LOADTEST_ENABLE_WRITES=1 only in a disposable test
environment.
"""
from __future__ import annotations

import os
import uuid
from typing import Any

from locust import HttpUser, between, task


API_KEY = os.getenv("LOADTEST_API_KEY", "demo-customer-token")
USER_ID = os.getenv("LOADTEST_USER_ID", "demo-user")
ORDER_NO = os.getenv("LOADTEST_ORDER_NO", "1001")
REFUND_ORDER_NO = os.getenv("LOADTEST_REFUND_ORDER_NO", "1002")
ENABLE_WRITES = os.getenv("LOADTEST_ENABLE_WRITES", "0").lower() in {"1", "true", "yes"}


class CustomerServiceUser(HttpUser):
    """One authenticated customer exercising independent chat sessions."""

    wait_time = between(0.5, 1.5)

    def on_start(self) -> None:
        self.headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    @staticmethod
    def _new_session(prefix: str) -> str:
        return f"loadtest-{prefix}-{uuid.uuid4().hex}"

    def _chat(self, *, session_id: str, message: str, name: str) -> dict[str, Any] | None:
        with self.client.post(
            "/chat",
            name=name,
            headers=self.headers,
            json={"session_id": session_id, "user_id": USER_ID, "message": message},
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"unexpected HTTP {response.status_code}: {response.text[:300]}")
                return None
            try:
                payload = response.json()
            except ValueError:
                response.failure("response is not valid JSON")
                return None
            if not isinstance(payload, dict) or not str(payload.get("reply", "")).strip():
                response.failure("missing non-empty reply")
                return None
            response.success()
            return payload

    @task(12)
    def knowledge_query(self) -> None:
        # "规则" + "说明" lets the deterministic intent router select knowledge over refund.
        result = self._chat(
            session_id=self._new_session("knowledge"),
            message="请说明退款相关的规则",
            name="POST /chat [knowledge]",
        )
        if result is not None and result.get("agent") != "knowledge_agent":
            # Mark a semantically wrong route as a failed load-test sample even if HTTP succeeded.
            # Locust has already recorded the request, so this remains diagnostic rather than a retry.
            self.environment.events.request.fire(
                request_type="CHECK", name="knowledge routed to knowledge_agent", response_time=0,
                response_length=0, exception=RuntimeError(f"unexpected agent: {result.get('agent')}"),
            )

    @task(8)
    def order_tracking(self) -> None:
        result = self._chat(
            session_id=self._new_session("order"),
            message=f"帮我查订单{ORDER_NO}的物流",
            name="POST /chat [order]",
        )
        if result is not None and result.get("agent") != "order_agent":
            self.environment.events.request.fire(
                request_type="CHECK", name="order routed to order_agent", response_time=0,
                response_length=0, exception=RuntimeError(f"unexpected agent: {result.get('agent')}"),
            )

    @task(6)
    def product_recommendation(self) -> None:
        result = self._chat(
            session_id=self._new_session("recommendation"),
            message="帮我推荐一下暖水袋",
            name="POST /chat [recommendation]",
        )
        if result is not None and result.get("agent") != "recommendation_agent":
            self.environment.events.request.fire(
                request_type="CHECK", name="recommendation routed to recommendation_agent", response_time=0,
                response_length=0, exception=RuntimeError(f"unexpected agent: {result.get('agent')}"),
            )

    @task(3)
    def refund_prepare_or_submit(self) -> None:
        session_id = self._new_session("refund")
        prepared = self._chat(
            session_id=session_id,
            message=f"订单{REFUND_ORDER_NO}可以退款吗",
            name="POST /chat [refund prepare]",
        )
        if prepared is None:
            return
        if prepared.get("requires_confirmation") is not True:
            self.environment.events.request.fire(
                request_type="CHECK", name="refund requires confirmation", response_time=0,
                response_length=0, exception=RuntimeError("refund was not held for confirmation"),
            )
            return
        if ENABLE_WRITES:
            submitted = self._chat(
                session_id=session_id,
                message="确认",
                name="POST /chat [refund confirm]",
            )
            if submitted is not None and submitted.get("status") != "finish":
                self.environment.events.request.fire(
                    request_type="CHECK", name="refund confirmation finishes", response_time=0,
                    response_length=0, exception=RuntimeError(f"unexpected status: {submitted.get('status')}"),
                )

    @task(1)
    def human_handoff(self) -> None:
        if not ENABLE_WRITES:
            return
        result = self._chat(
            session_id=self._new_session("handoff"),
            message="我要人工客服",
            name="POST /chat [handoff]",
        )
        if result is not None and result.get("agent") != "handoff_agent":
            self.environment.events.request.fire(
                request_type="CHECK", name="handoff routed to handoff_agent", response_time=0,
                response_length=0, exception=RuntimeError(f"unexpected agent: {result.get('agent')}"),
            )
