"""Async boundary for the demo's blocking adapters.

SQLite, Chroma and PBKDF2 are
deliberately kept behind this function.  Their synchronous clients therefore
never run on FastAPI's event loop, while the domain layer can be migrated to
native async drivers independently without changing HTTP behaviour.
"""
from __future__ import annotations

from functools import partial
from typing import Any, Callable, TypeVar

from starlette.concurrency import run_in_threadpool


T = TypeVar("T")


async def run_blocking(function: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Offload a complete synchronous operation; started transactions finish safely."""
    return await run_in_threadpool(partial(function, *args, **kwargs))
