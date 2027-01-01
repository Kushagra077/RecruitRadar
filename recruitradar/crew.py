"""Crew assembly + typed entry points.

Each agent runs as its own one-task crew so the unit of work is small and easy to
parallelize (the pipeline fans these out across resumes). Every call returns the
typed Pydantic result; usage.py records what it cost, by agent and resume.
"""

from __future__ import annotations

import re
import time

import litellm
from crewai import Agent, Crew, Process, Task
from pydantic import BaseModel

from .agents import (
    build_interview_designer,
    build_jd_analyst,
    build_outreach_drafter,
    build_resume_scorer,
    build_tracker,
)
from .config import LLM_ATTEMPTS, MAX_RETRY_WAIT
from .models import (
    CandidateScore,
    InterviewKit,
    JobCriteria,
    OutreachEmail,
    ResumeScoreDraft,
    TrackerGuidance,
)
from .parsing import ParsedDocument
from .tasks import (
    build_interview_task,
    build_jd_task,
    build_outreach_task,
    build_score_task,
    build_tracker_task,
)
from .usage import calls_for

_BUSY = (
    litellm.RateLimitError,
    litellm.ServiceUnavailableError,
    litellm.InternalServerError,
    litellm.Timeout,
    litellm.APIConnectionError,
)

# Groq's codes for a reply that broke the output format. It's random, so a new try helps.
_MALFORMED = ("tool_use_failed", "output_parse_failed", "json_validate_failed")


def _retry_wait(error: BaseException, attempt: int) -> float | None:
    """Seconds to wait before trying again, or None if trying again can't help.

    CrewAI and Instructor wrap the provider's error, so look through the whole chain.
    """
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    text = " ".join(str(e) for e in chain)
    if any(code in text for code in _MALFORMED):
        return 1.0
    names = tuple(cls.__name__ for cls in _BUSY)
    busy = any(isinstance(e, _BUSY) for e in chain) or any(n in text for n in names)
    if not busy:
        return None
    # Groq says how long to wait. The extra second covers other calls in flight.
    hint = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    wait = int(hint[1] or 0) * 60 + float(hint[2]) + 1 if hint else 2.0**attempt
    return min(wait, MAX_RETRY_WAIT)


def _kickoff(agent: Agent, task: Task):
    for attempt in range(1, LLM_ATTEMPTS + 1):
        try:
            crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
            return crew.kickoff()
        except Exception as e:
            wait = _retry_wait(e, attempt)
            if wait is None or attempt == LLM_ATTEMPTS:
                raise
            time.sleep(wait)


def _run[T: BaseModel](agent: Agent, task: Task, model: type[T]) -> T:
    out = _kickoff(agent, task)
    result = out.pydantic
    if result is None and getattr(out, "json_dict", None):
        result = model.model_validate(out.json_dict)
    if result is None:
        raise RuntimeError(f"{model.__name__} structured output was empty; raw: {out.raw[:200]!r}")
    return result


def analyze_jd(jd_text: str) -> JobCriteria:
    agent = build_jd_analyst()
    with calls_for("jd_analyst"):
        return _run(agent, build_jd_task(agent, jd_text), JobCriteria)


def score_resume(criteria: JobCriteria, parsed: ParsedDocument) -> ResumeScoreDraft:
    agent = build_resume_scorer()
    with calls_for("resume_scorer", parsed.source_file):
        return _run(agent, build_score_task(agent, criteria, parsed), ResumeScoreDraft)


def design_interview(criteria: JobCriteria, score: CandidateScore) -> InterviewKit:
    agent = build_interview_designer()
    with calls_for("interview_designer", score.source_file):
        return _run(agent, build_interview_task(agent, criteria, score), InterviewKit)


def draft_outreach(
    criteria: JobCriteria, score: CandidateScore, decision: str
) -> OutreachEmail:
    agent = build_outreach_drafter()
    with calls_for("outreach_drafter", score.source_file):
        return _run(agent, build_outreach_task(agent, criteria, score, decision), OutreachEmail)


def tracker_guidance(score: CandidateScore, stage: str) -> TrackerGuidance:
    agent = build_tracker()
    with calls_for("tracker", score.source_file):
        return _run(agent, build_tracker_task(agent, score, stage), TrackerGuidance)
