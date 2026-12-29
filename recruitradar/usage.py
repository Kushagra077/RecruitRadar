"""Token and cost totals for one run, counted by LiteLLM itself.

CrewAI's own usage numbers stay at zero for structured-output calls, which is every
call here, so this listens to LiteLLM instead.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Self

import litellm
from litellm.integrations.custom_logger import CustomLogger


class UsageCounter(CustomLogger):
    """Adds up successful calls while it is active: ``with UsageCounter() as usage``."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        self.totals: dict[str, float] = {
            "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
        }

    def log_success_event(self, kwargs: dict, response_obj: Any, start_time, end_time) -> None:
        usage = getattr(response_obj, "usage", None)
        with self._lock:
            call_id = str(kwargs.get("litellm_call_id") or id(response_obj))
            if call_id in self._seen:
                return
            self._seen.add(call_id)
            self.totals["llm_calls"] += 1
            self.totals["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            self.totals["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
            self.totals["cost_usd"] += kwargs.get("response_cost") or 0.0

    def __enter__(self) -> Self:
        litellm.success_callback.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        time.sleep(0.5)  # LiteLLM reports from a background thread; let the last call land
        litellm.success_callback[:] = [c for c in litellm.success_callback if c is not self]

    def summary(self) -> dict[str, float]:
        with self._lock:
            return {**self.totals, "cost_usd": round(self.totals["cost_usd"], 5)}
