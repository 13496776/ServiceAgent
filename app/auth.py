"""Small, explicit authentication boundary for the demo API.

Production deployments must set CUSTOMER_SERVICE_API_KEYS to a JSON mapping
of API key to principal data.  The two development keys below exist solely so
the checked-in demo and its tests have an authenticated path.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .mcp_client import CustomerServiceMCPClient


@dataclass(frozen=True)
class Principal:
    user_id: str
    customer_no: str | None
    role: str


_bearer = HTTPBearer(auto_error=False)
_DEV_KEYS = {
    "demo-customer-token": Principal("demo-user", "CUST-001", "customer"),
    "demo-admin-token": Principal("demo-admin", None, "admin"),
}
_TOKEN_TTL_SECONDS = int(os.getenv("AUTH_TOKEN_TTL_SECONDS", "3600"))


def _base64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _base64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _token_secret() -> bytes:
    # Development fallback keeps the demo runnable. Production must set a
    # long random AUTH_TOKEN_SECRET shared by every application instance.
    return os.getenv("AUTH_TOKEN_SECRET", "development-only-change-me").encode("utf-8")


_account_service = CustomerServiceMCPClient()


async def close_auth_service() -> None:
    await _account_service.aclose()


def issue_access_token(principal: Principal, session_version: int) -> tuple[str, int]:
    expires_at = int(time.time()) + _TOKEN_TTL_SECONDS
    payload = {
        "sub": principal.user_id,
        "customer_no": principal.customer_no,
        "role": principal.role,
        "session_version": session_version,
        "exp": expires_at,
    }
    encoded = _base64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signature = hmac.new(_token_secret(), encoded.encode("ascii"), hashlib.sha256).digest()
    return f"{encoded}.{_base64url_encode(signature)}", expires_at


async def _session_principal(token: str) -> Principal | None:
    try:
        encoded, provided_signature = token.split(".", 1)
        expected_signature = _base64url_encode(hmac.new(_token_secret(), encoded.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(provided_signature, expected_signature):
            return None
        payload = json.loads(_base64url_decode(encoded))
        if not isinstance(payload, dict) or int(payload["exp"]) < int(time.time()):
            return None
        if payload.get("role") != "customer" or not isinstance(payload.get("sub"), str) or not isinstance(payload.get("customer_no"), str):
            return None
        current = await _account_service.call(
            "session_principal",
            user_id=payload["sub"],
            customer_no=payload["customer_no"],
            session_version=int(payload["session_version"]),
        )
        return Principal(**current) if current else None
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _configured_keys() -> dict[str, Principal]:
    raw = os.getenv("CUSTOMER_SERVICE_API_KEYS", "").strip()
    if not raw:
        return _DEV_KEYS
    try:
        parsed = json.loads(raw)
        return {
            key: Principal(
                user_id=value["user_id"],
                customer_no=value.get("customer_no"),
                role=value.get("role", "customer"),
            )
            for key, value in parsed.items()
        }
    except (TypeError, KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError("CUSTOMER_SERVICE_API_KEYS must be a JSON API-key mapping") from exc


async def current_principal(
    credentials: HTTPAuthorizationCredentials | None = Security(_bearer),
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Bearer authentication is required")
    principal = _configured_keys().get(credentials.credentials) or await _session_principal(credentials.credentials)
    if principal is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return principal


async def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
    if principal.role != "admin":
        raise HTTPException(status_code=403, detail="Admin role is required")
    return principal
