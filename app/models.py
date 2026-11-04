from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4000)
    user_id: str = Field(default="demo-user", min_length=1, max_length=128)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: str
    agent: str
    requires_confirmation: bool = False
    trace: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    intent_confidence: float = 0.0
    intent_candidates: list[dict[str, Any]] = Field(default_factory=list)
    status: str = "finished"
    termination_reason: str = "finish"
    rounds: int = 0
    summary: dict[str, Any] = Field(default_factory=dict)


class SessionResponse(BaseModel):
    session_id: str
    messages: list[dict[str, str]]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    llm_available: bool
    mode: str
