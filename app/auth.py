"""Small, explicit authentication boundary for the demo API.

Production deployments must set CUSTOMER_SERVICE_API_KEYS to a JSON mapping
of API key to principal data.  The two development keys below exist solely so
the checked-in demo and its tests have an authenticated path.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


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
    principal = _configured_keys().get(credentials.credentials)
    if principal is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return principal


async def require_admin(principal: Principal = Depends(current_principal)) -> Principal:
    if principal.role != "admin":
        raise HTTPException(status_code=403, detail="Admin role is required")
    return principal
