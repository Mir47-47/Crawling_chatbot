from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator


@dataclass
class ToolBudget:
    deadline: float | None
    max_fetches: int
    fetches: int = 0


_CURRENT_BUDGET: ContextVar[ToolBudget | None] = ContextVar("CURRENT_TOOL_BUDGET", default=None)


@contextmanager
def tool_budget(total_timeout_seconds: int = 0, max_fetches: int = 0) -> Iterator[ToolBudget]:
    deadline = time.monotonic() + total_timeout_seconds if total_timeout_seconds > 0 else None
    budget = ToolBudget(deadline=deadline, max_fetches=max_fetches)
    token = _CURRENT_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _CURRENT_BUDGET.reset(token)


def register_fetch(url: str) -> str | None:
    budget = _CURRENT_BUDGET.get()
    if budget is None:
        return None
    if budget.deadline is not None and time.monotonic() >= budget.deadline:
        return f"tool total timeout before fetch: {url}"
    if budget.max_fetches > 0 and budget.fetches >= budget.max_fetches:
        return f"tool fetch budget exhausted ({budget.max_fetches})"
    budget.fetches += 1
    return None
