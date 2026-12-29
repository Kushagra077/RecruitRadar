"""LangSmith observability (monitoring only).

Two layers:
  * LiteLLM's native LangSmith callback captures every LLM + embedding call CrewAI
    makes (`litellm.callbacks = ["langsmith"]`).
  * `@traceable` wrappers on pipeline stages give the trace tree an agent/task shape,
    with the LLM calls nested underneath.

Both are off unless ``LANGSMITH_TRACING=true`` and a key is set: traces contain resume
text, so sending them is opt-in.
"""

from __future__ import annotations

import os

# `traceable` is always importable (langsmith is a dependency); it self-disables
# when LANGSMITH_TRACING is not enabled, so decorating is always safe.
from langsmith import traceable  # noqa: F401  (re-exported for the pipeline)

from .config import LANGSMITH_API_KEY, LANGSMITH_PROJECT, LANGSMITH_TRACING

_initialized = False


def init_observability() -> bool:
    """Wire the LiteLLM -> LangSmith callback. Returns True if tracing is active."""
    global _initialized
    if _initialized:
        return True
    if not (LANGSMITH_API_KEY and LANGSMITH_TRACING):
        return False

    import litellm

    os.environ.setdefault("LANGSMITH_PROJECT", LANGSMITH_PROJECT)

    callbacks = list(litellm.callbacks or [])
    if "langsmith" not in callbacks:
        callbacks.append("langsmith")
    litellm.callbacks = callbacks

    _initialized = True
    return True
