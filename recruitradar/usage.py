"""Tokens, cost and time for one run, per call, counted by LiteLLM itself.

CrewAI's own usage numbers stay at zero for structured-output calls, which is every
call here, so this listens to LiteLLM instead.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Self

import litellm
from litellm.integrations.custom_logger import CustomLogger

# Who the current call is for: (agent, resume file). CrewAI and LiteLLM both copy the
# context into their worker threads, so the callbacks below still see it.
_caller: ContextVar[tuple[str, str]] = ContextVar("recruitradar_caller", default=("other", ""))


@contextmanager
def calls_for(agent: str, resume: str = "") -> Iterator[None]:
    """Attribute every model call inside the block to this agent and resume."""
    token = _caller.set((agent, resume))
    try:
        yield
    finally:
        _caller.reset(token)


class UsageCounter(CustomLogger):
    """Keeps a line per call while it is active: ``with UsageCounter() as usage``."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        self.calls: list[dict[str, Any]] = []

    def log_success_event(self, kwargs: dict, response_obj: Any, start_time, end_time) -> None:
        self._add_call(kwargs, response_obj, start_time, end_time)

    def log_failure_event(self, kwargs: dict, response_obj: Any, start_time, end_time) -> None:
        # A failed call has no tokens to bill but can take as long as the timeout.
        error = type(kwargs.get("exception")).__name__
        self._add_call(kwargs, None, start_time, end_time, error=error)

    def _add_call(self, kwargs: dict, response_obj: Any, start_time, end_time, error: str = "") -> None:
        usage = getattr(response_obj, "usage", None)
        agent, resume = _caller.get()
        with self._lock:
            call_id = str(kwargs.get("litellm_call_id") or id(response_obj))
            if call_id in self._seen:
                return
            self._seen.add(call_id)
            self.calls.append({
                "start": start_time,
                "end": end_time,
                "agent": agent,
                "resume": resume,
                "model": kwargs.get("model") or "",
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "cost_usd": 0.0 if error else round(kwargs.get("response_cost") or 0.0, 8),
                "seconds": round((end_time - start_time).total_seconds(), 3),
                "error": error,
            })

    def __enter__(self) -> Self:
        litellm.success_callback.append(self)
        litellm.failure_callback.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        time.sleep(0.5)  # LiteLLM reports from a background thread; let the last call land
        for callbacks in (litellm.success_callback, litellm.failure_callback):
            callbacks[:] = [c for c in callbacks if c is not self]

    def summary(self) -> dict[str, Any]:
        """Totals, the same numbers per agent and per resume, and the calls themselves.

        Seconds are added across calls that ran at the same time, so ``call_seconds`` plus
        ``wait_seconds`` can be more than the run's elapsed time.
        """
        with self._lock:
            calls = _with_waits(self.calls)
        return {
            **_totals(calls),
            "by_agent": _grouped("agent", calls),
            "by_resume": _grouped("resume", calls),
            "calls": calls,
        }


def _with_waits(calls: list[dict]) -> list[dict]:
    """The calls in order, each with the seconds waited since the failed try before it.

    CrewAI and ``crew._kickoff`` both sleep before a retry. Reading the wait from the gap
    between the calls covers both.
    """
    previous: dict[tuple[str, str], dict] = {}
    rows = []
    for call in sorted(calls, key=lambda c: c["start"]):
        caller = (call["agent"], call["resume"])
        failed = previous.get(caller)
        waited = 0.0
        if failed and failed["error"]:
            waited = max(0.0, (call["start"] - failed["end"]).total_seconds())
        previous[caller] = call
        row = {k: v for k, v in call.items() if k not in ("start", "end")}
        rows.append({**row, "waited": round(waited, 3)})
    return rows


def _totals(calls: list[dict]) -> dict[str, float]:
    return {
        "llm_calls": sum(not c["error"] for c in calls),
        "failed_calls": sum(bool(c["error"]) for c in calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "cost_usd": round(sum(c["cost_usd"] for c in calls), 8),
        "call_seconds": round(sum(c["seconds"] for c in calls), 3),
        "wait_seconds": round(sum(c["waited"] for c in calls), 3),
    }


def _grouped(key: str, calls: list[dict]) -> dict[str, dict[str, float]]:
    """Totals for each agent or resume. Work for the whole run, like reading the JD, has no resume."""
    names = sorted({c[key] for c in calls} - {""})
    return {name: _totals([c for c in calls if c[key] == name]) for name in names}
