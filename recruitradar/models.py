"""Pydantic data contracts — the typed boundaries between every agent.

Two-layer design for the scorer:
  * `ResumeScoreDraft` is what the LLM is allowed to emit (per-criterion 0-1 judgments
    + evidence-cited skill matches). It deliberately does NOT contain the final score.
  * `CandidateScore` is the final record. `total_score` is computed in `scoring.py`
    (deterministic weighted sum), never by the model — so "Why 73?" is arithmetic, not vibes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --- JD analysis -----------------------------------------------------------


class JobCriteria(BaseModel):
    """Structured output of the JD Analyst agent."""

    title: str
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years_experience: int | None = None
    culture_signals: list[str] = Field(default_factory=list)


# --- Resume scoring --------------------------------------------------------


class SkillMatch(BaseModel):
    """One JD skill, judged against a resume, with verbatim evidence."""

    skill: str
    status: Literal["found", "not_found"]
    # Required (verbatim from the resume) when status == "found". The hallucination
    # guard verifies this quote actually exists in the parsed text.
    evidence_quote: str | None = None
    evidence_location: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class DraftCriterion(BaseModel):
    """An LLM judgment for a single criterion (0-1). Weight is injected later."""

    name: str
    raw_score: float = Field(ge=0.0, le=1.0)
    reasoning: str


class ResumeScoreDraft(BaseModel):
    """Exact structured output the Resume Scorer agent must return."""

    candidate_name: str
    # Only a hint in the schema, not a check: without it a small local model that is held
    # to the schema can repeat the same criteria until it runs out of room.
    criteria: list[DraftCriterion] = Field(json_schema_extra={"minItems": 4, "maxItems": 4})
    skill_matches: list[SkillMatch]
    summary: str


class CriterionScore(BaseModel):
    """Final per-criterion line in the explainability breakdown."""

    name: str
    weight: float
    raw_score: float = Field(ge=0.0, le=1.0)
    contribution: float  # round(weight * raw_score * 100, 1) — points toward the total
    reasoning: str


class CandidateScore(BaseModel):
    """Final, fully-explainable candidate score."""

    candidate_name: str
    source_file: str
    total_score: int = Field(ge=0, le=100)  # COMPUTED, not emitted by the LLM
    criteria: list[CriterionScore]
    skill_matches: list[SkillMatch]
    summary: str
    flags: list[str] = Field(default_factory=list)

    @property
    def scoring_failed(self) -> bool:
        """The 0 means "not scored", so it must not lead to a rejection."""
        return any(f.startswith("scoring-failed:") for f in self.flags)

    @property
    def suspicious(self) -> bool:
        """The resume has text aimed at the reviewer, or text a person can't see. The score
        can't be trusted in either direction, so a person decides."""
        return any(f.startswith(("text-for-reviewer:", "hidden-text:")) for f in self.flags)


# --- Interview kit ---------------------------------------------------------


class Question(BaseModel):
    text: str
    rationale: str  # what a strong answer looks like
    tied_to: str    # which criterion/skill this probes


class InterviewKit(BaseModel):
    technical_questions: list[Question]
    behavioral_questions: list[Question]


# --- Outreach --------------------------------------------------------------


class OutreachEmail(BaseModel):
    # "review" is set in code when scoring failed or the score is near the cutoff. No email
    # is drafted for it, because a person has not decided yet.
    decision: Literal["invite", "reject", "review"]
    subject: str
    body: str
    personalization_notes: list[str] = Field(default_factory=list)


# --- Aggregate -------------------------------------------------------------


class TrackerGuidance(BaseModel):
    """LLM-authored narrative the Tracker agent attaches to a candidate record."""

    next_action: str
    follow_up_note: str


class ScreeningResult(BaseModel):
    """The unit the UI, CSV export and tracker all consume."""

    score: CandidateScore
    interview_kit: InterviewKit | None = None
    outreach: OutreachEmail

    @property
    def name(self) -> str:
        return self.score.candidate_name
