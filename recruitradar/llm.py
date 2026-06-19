"""LLM factory — Gemini for reasoning, Groq for speed.

CrewAI routes through LiteLLM, so model strings carry the provider prefix
(``gemini/...``, ``groq/...``). Keys are read at call time from config.
"""

from __future__ import annotations

from crewai import LLM

from .config import (
    DRAFTING_TEMPERATURE,
    FAST_MODEL,
    GEMINI_API_KEY,
    GROQ_API_KEY,
    REASONING_MODEL,
    SCORING_TEMPERATURE,
)


# is_litellm=True forces CrewAI to route through LiteLLM rather than its native
# provider SDKs. This is deliberate: the LangSmith monitoring hooks into LiteLLM's
# callback, so every Gemini/Groq call must flow through LiteLLM to be traced.


def reasoning_llm(temperature: float = SCORING_TEMPERATURE) -> LLM:
    """Gemini — used where judgment quality matters (scoring, interview design)."""
    return LLM(model=REASONING_MODEL, temperature=temperature, api_key=GEMINI_API_KEY, is_litellm=True)


def fast_llm(temperature: float = SCORING_TEMPERATURE) -> LLM:
    """Groq — used where speed/cost matter (JD parse, outreach, tracker)."""
    return LLM(model=FAST_MODEL, temperature=temperature, api_key=GROQ_API_KEY, is_litellm=True)


def drafting_llm() -> LLM:
    """Groq with a little warmth for natural-sounding outreach copy."""
    return fast_llm(temperature=DRAFTING_TEMPERATURE)
