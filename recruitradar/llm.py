"""LLM factory — Gemini for reasoning, Groq for speed.

CrewAI routes through LiteLLM, so model strings carry the provider prefix
(``gemini/...``, ``groq/...``). Keys are read at call time from config.
"""

from __future__ import annotations

import litellm
from crewai import LLM

from .config import (
    DRAFTING_TEMPERATURE,
    FAST_MODEL,
    GEMINI_API_KEY,
    GROQ_API_KEY,
    LLM_TIMEOUT_SECONDS,
    REASONING_MODEL,
    SCORING_TEMPERATURE,
)

# is_litellm=True forces CrewAI to route through LiteLLM rather than its native
# provider SDKs. This is deliberate: the LangSmith monitoring hooks into LiteLLM's
# callback, so every Gemini/Groq call must flow through LiteLLM to be traced.

# CrewAI's structured-output calls ignore the LLM object's timeout, so set the default too.
litellm.request_timeout = LLM_TIMEOUT_SECONDS


def _llm(model: str, temperature: float, api_key: str | None) -> LLM:
    return LLM(
        model=model,
        temperature=temperature,
        api_key=api_key,
        is_litellm=True,
        timeout=LLM_TIMEOUT_SECONDS,
    )


def reasoning_llm(temperature: float = SCORING_TEMPERATURE) -> LLM:
    """Gemini — used where judgment quality matters (scoring, interview design)."""
    return _llm(REASONING_MODEL, temperature, GEMINI_API_KEY)


def fast_llm(temperature: float = SCORING_TEMPERATURE) -> LLM:
    """Groq — used where speed/cost matter (JD parse, outreach, tracker)."""
    return _llm(FAST_MODEL, temperature, GROQ_API_KEY)


def drafting_llm() -> LLM:
    """Groq with a little warmth for natural-sounding outreach copy."""
    return fast_llm(temperature=DRAFTING_TEMPERATURE)
