"""Crew assembly + typed entry points.

Each agent runs as its own one-task crew so the unit of work is small and easy to
parallelize (the pipeline fans these out across resumes). Every call returns the
typed Pydantic result plus a usage dict for the run manifest.
"""

from __future__ import annotations

from crewai import Agent, Crew, Process, Task
from pydantic import BaseModel

from .agents import (
    build_interview_designer,
    build_jd_analyst,
    build_outreach_drafter,
    build_resume_scorer,
    build_tracker,
)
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


def _usage(crew: Crew) -> dict:
    m = getattr(crew, "usage_metrics", None)
    if m is None:
        return {}
    if isinstance(m, dict):
        return m
    try:
        return m.model_dump()
    except Exception:  # noqa: BLE001 — usage stats are optional, never fail a run for them
        return {}


def _run[T: BaseModel](agent: Agent, task: Task, model: type[T]) -> tuple[T, dict]:
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    out = crew.kickoff()
    result = out.pydantic
    if result is None and getattr(out, "json_dict", None):
        result = model.model_validate(out.json_dict)
    if result is None:
        raise RuntimeError(f"{model.__name__} structured output was empty; raw: {out.raw[:200]!r}")
    return result, _usage(crew)


def analyze_jd(jd_text: str) -> tuple[JobCriteria, dict]:
    agent = build_jd_analyst()
    return _run(agent, build_jd_task(agent, jd_text), JobCriteria)


def score_resume(criteria: JobCriteria, parsed: ParsedDocument) -> tuple[ResumeScoreDraft, dict]:
    agent = build_resume_scorer()
    return _run(agent, build_score_task(agent, criteria, parsed), ResumeScoreDraft)


def design_interview(criteria: JobCriteria, score: CandidateScore) -> tuple[InterviewKit, dict]:
    agent = build_interview_designer()
    return _run(agent, build_interview_task(agent, criteria, score), InterviewKit)


def draft_outreach(
    criteria: JobCriteria, score: CandidateScore, decision: str
) -> tuple[OutreachEmail, dict]:
    agent = build_outreach_drafter()
    return _run(agent, build_outreach_task(agent, criteria, score, decision), OutreachEmail)


def tracker_guidance(score: CandidateScore, stage: str) -> tuple[TrackerGuidance, dict]:
    agent = build_tracker()
    return _run(agent, build_tracker_task(agent, score, stage), TrackerGuidance)
