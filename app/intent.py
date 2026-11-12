from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

if TYPE_CHECKING:
    from .llm_runtime import LLMRuntime


@dataclass
class IntentDecision:
    intent: str
    confidence: float
    candidates: list[dict[str, float]]
    entities: dict[str, str]
    signals: dict[str, float]


class LLMIntentPayload(BaseModel):
    """The constrained LLM result used before worker routing."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal["human_handoff", "order_tracking", "refund", "account", "technical_support", "knowledge", "product_recommendation"]
    order_no: str | None = None


class FusionIntentRecognizer:
    """Uses an LLM for classification and falls back to lexical routing when needed."""

    RULES = {
        "human_handoff": ("人工", "投诉", "举报", "生气", "转接"),
        "order_tracking": ("订单", "物流", "快递", "单号", "到哪里", "什么时候到"),
        "refund": ("退款", "退货", "售后", "取消订单"),
        "account": ("账户", "账号", "登录", "密码", "手机号", "会员"),
        "technical_support": ("技术", "故障", "报错", "无法使用", "工单", "崩溃"),
        "product_recommendation": ("推荐", "选购", "买什么", "商品推荐", "产品推荐", "哪个好"),
        "knowledge": ("政策", "规则", "说明", "怎么", "如何"),
    }

    _LLM_PROMPT = (
        "Classify this customer-service message. Return strict JSON only: "
        '{"intent":"one of human_handoff, order_tracking, refund, account, technical_support, knowledge, product_recommendation",'
        '"order_no":"a 4+ digit order number from the message, or null"}. '
        "Use product_recommendation when the user asks to choose, compare, find, or recommend products, including a generic "
        "request such as 'recommend a product'. Use knowledge for policy or how-to questions. "
        "Do not infer an order number that is absent."
    )

    async def recognize(self, message: str, task_state: dict[str, str] | None = None, llm: "LLMRuntime | None" = None) -> IntentDecision:
        if llm and llm.available:
            raw = await llm.answer(self._LLM_PROMPT, message, [], max_tokens=200)
            if raw:
                try:
                    parsed = LLMIntentPayload.model_validate_json(raw.removeprefix("```json").removesuffix("```").strip())
                    entities: dict[str, str] = {}
                    if parsed.order_no and re.fullmatch(r"[0-9]{4,}", parsed.order_no):
                        entities["order_no"] = parsed.order_no
                    return IntentDecision(
                        parsed.intent,
                        1.0,
                        [{"intent": parsed.intent, "score": 1.0}],
                        entities,
                        {"llm": 1.0},
                    )
                except (AttributeError, ValidationError):
                    pass

        # Rules are deliberately evaluated only when the LLM is unavailable,
        # produces no response, or fails the strict response schema.
        return self._rule_decision(message, task_state)

    def _rule_decision(self, message: str, task_state: dict[str, str] | None = None) -> IntentDecision:
        scores = {intent: 0.0 for intent in self.RULES}
        lowered = message.lower()
        for intent, keywords in self.RULES.items():
            scores[intent] += sum(1.0 for keyword in keywords if keyword in lowered)

        entities: dict[str, str] = {}
        order_match = re.search(r"(?:订单号|订单|单号)?\s*([0-9]{4,})", message)
        if order_match:
            entities["order_no"] = order_match.group(1)
            scores["order_tracking"] += 2.0
            if any(word in message for word in ("退款", "退货")):
                scores["refund"] += 2.0

        # A policy/rule question does not start a transactional refund flow.
        # Keep explicit order-number refund requests on the dedicated workflow.
        if "order_no" not in entities and any(word in message for word in ("政策", "规则", "说明", "条件")):
            scores["knowledge"] += 2.0

        # The previous unfinished task is a separate context channel, not a hard rule.
        if task_state and task_state.get("intent") in scores:
            scores[task_state["intent"]] += 0.5
        if task_state and task_state.get("order_no") and any(word in message for word in ("这个", "它", "退款", "物流")):
            entities.setdefault("order_no", task_state["order_no"])
            scores["order_tracking"] += 0.8
        if task_state and task_state.get("intent") == "product_recommendation" and any(
            word in message for word in ("不满意", "不喜欢", "换一个", "换些", "其他", "再推荐")
        ):
            # A dissatisfied follow-up belongs to the recommendation dialogue;
            # the worker will ask for the missing scenario instead of guessing.
            scores["product_recommendation"] += 3.0

        if not any(scores.values()):
            scores["knowledge"] = 0.5
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best, best_score = ranked[0]
        # An explicit refund request with an order id is a more specific workflow
        # than generic order tracking, including when lexical scores tie.
        if "order_no" in entities and any(word in message for word in ("退款", "退货", "取消订单")):
            best, best_score = "refund", scores["refund"]
            ranked = sorted(scores.items(), key=lambda item: (item[0] == "refund", item[1]), reverse=True)
        total = sum(scores.values()) or 1.0
        return IntentDecision(best, round(best_score / total, 3), [{"intent": intent, "score": round(score, 3)} for intent, score in ranked if score > 0], entities, scores)
