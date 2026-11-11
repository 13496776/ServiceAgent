"""Async boundary for the demo's blocking adapters.

SQLite, Chroma, PBKDF2 and the optional command-line integrations are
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
    """Run a blocking adapter in Starlette's shared, cancellation-aware pool."""
    return await run_in_threadpool(partial(function, *args, **kwargs))
