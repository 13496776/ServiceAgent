from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class IntentDecision:
    intent: str
    confidence: float
    candidates: list[dict[str, float]]
    entities: dict[str, str]
    signals: dict[str, float]


class FusionIntentRecognizer:
    """Fuses lexical, entity and dialogue-state signals instead of a single keyword route."""

    RULES = {
        "human_handoff": ("人工", "投诉", "举报", "生气", "转接"),
        "order_tracking": ("订单", "物流", "快递", "单号", "到哪里", "什么时候到"),
        "refund": ("退款", "退货", "售后", "取消订单"),
        "account": ("账户", "账号", "登录", "密码", "手机号", "会员"),
        "technical_support": ("技术", "故障", "报错", "无法使用", "工单", "崩溃"),
        "knowledge": ("政策", "规则", "说明", "怎么", "如何"),
    }

    def recognize(self, message: str, task_state: dict[str, str] | None = None) -> IntentDecision:
        scores = {intent: 0.0 for intent in self.RULES}
        lowered = message.lower()
        for intent, keywords in self.RULES.items():
            scores[intent] += sum(1.0 for keyword in keywords if keyword in lowered)

        entities: dict[str, str] = {}
        order_match = re.search(r"(?:订单号|订单|单号)?\s*([0-9]{4,})", message)
        if order_match:
            entities["order_id"] = order_match.group(1)
            scores["order_tracking"] += 2.0
            if any(word in message for word in ("退款", "退货")):
                scores["refund"] += 2.0

        # The previous unfinished task is a separate context channel, not a hard rule.
        if task_state and task_state.get("intent") in scores:
            scores[task_state["intent"]] += 0.5
        if task_state and task_state.get("order_id") and any(word in message for word in ("这个", "它", "退款", "物流")):
            entities.setdefault("order_id", task_state["order_id"])
            scores["order_tracking"] += 0.8

        if not any(scores.values()):
            scores["knowledge"] = 0.5
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best, best_score = ranked[0]
        # An explicit refund request with an order id is a more specific workflow
        # than generic order tracking, including when lexical scores tie.
        if "order_id" in entities and any(word in message for word in ("退款", "退货", "取消订单")):
            best, best_score = "refund", scores["refund"]
            ranked = sorted(scores.items(), key=lambda item: (item[0] == "refund", item[1]), reverse=True)
        total = sum(scores.values()) or 1.0
        return IntentDecision(best, round(best_score / total, 3), [{"intent": intent, "score": round(score, 3)} for intent, score in ranked if score > 0], entities, scores)
