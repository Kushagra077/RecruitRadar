"""Pipeline integration test with the LLM crew mocked out (no network).

Exercises the real wiring: embedding pass-through, the evidence guard lowering a
score, deterministic ranking, top-K interview gating, tracker persistence, export.
"""

from __future__ import annotations

import pytest

from recruitradar import crew, pipeline
from recruitradar.export import export_results, results_table
from recruitradar.models import (
    DraftCriterion,
    InterviewKit,
    JobCriteria,
    OutreachEmail,
    Question,
    ResumeScoreDraft,
    SkillMatch,
)
from recruitradar.parsing import ParsedDocument
from recruitradar.tracker.store import Stage, TrackerStore

STRONG = ParsedDocument(
    source_file="strong.pdf",
    guessed_name="Strong Sam",
    text="Built deep learning models in PyTorch. Strong Python engineering. Deployed on AWS.",
)
FAB = ParsedDocument(
    source_file="fab.pdf",
    guessed_name="Fabricating Fran",
    text="Strong Python engineering. Built data pipelines.",
)

CRITERIA = JobCriteria(
    title="Senior ML Engineer",
    must_have_skills=["Python", "PyTorch", "AWS"],
    nice_to_have_skills=["Docker"],
    min_years_experience=5,
    culture_signals=["ownership"],
)


def _draft(name, matches, exp=0.8, culture=0.8):
    return ResumeScoreDraft(
        candidate_name=name,
        criteria=[
            DraftCriterion(name="must_have_skills", raw_score=0.0, reasoning="llm"),
            DraftCriterion(name="experience", raw_score=exp, reasoning="llm"),
            DraftCriterion(name="nice_to_have_skills", raw_score=0.0, reasoning="llm"),
            DraftCriterion(name="culture", raw_score=culture, reasoning="llm"),
        ],
        skill_matches=matches,
        summary=f"{name} summary",
    )


@pytest.fixture(autouse=True)
def mock_crew(monkeypatch):
    monkeypatch.setattr(crew, "analyze_jd", lambda jd: CRITERIA)

    def score(criteria, parsed):
        if parsed.source_file == "strong.pdf":
            matches = [
                SkillMatch(skill="Python", status="found", evidence_quote="Strong Python engineering", confidence=0.9),
                SkillMatch(skill="PyTorch", status="found", evidence_quote="deep learning models in PyTorch", confidence=0.9),
                SkillMatch(skill="AWS", status="found", evidence_quote="Deployed on AWS", confidence=0.9),
                SkillMatch(skill="Docker", status="not_found", confidence=0.0),
            ]
            return _draft("Strong Sam", matches)
        # Fabricated PyTorch + AWS quotes that are NOT in the resume text.
        matches = [
            SkillMatch(skill="Python", status="found", evidence_quote="Strong Python engineering", confidence=0.9),
            SkillMatch(skill="PyTorch", status="found", evidence_quote="led the PyTorch team at NASA", confidence=0.9),
            SkillMatch(skill="AWS", status="found", evidence_quote="architected a huge AWS platform", confidence=0.9),
            SkillMatch(skill="Docker", status="not_found", confidence=0.0),
        ]
        return _draft("Fabricating Fran", matches, exp=0.7, culture=0.6)

    monkeypatch.setattr(crew, "score_resume", score)
    monkeypatch.setattr(
        crew, "draft_outreach",
        lambda criteria, s, decision: OutreachEmail(decision=decision, subject="s", body="b"),
    )
    monkeypatch.setattr(
        crew, "design_interview",
        lambda criteria, s: InterviewKit(
                technical_questions=[Question(text="t", rationale="r", tied_to="x")] * 3,
                behavioral_questions=[Question(text="b", rationale="r", tied_to="x")] * 2,
            ),
    )
    monkeypatch.setattr(crew, "tracker_guidance", lambda s, stage: _guidance())


def _guidance():
    from recruitradar.models import TrackerGuidance

    return TrackerGuidance(next_action="Schedule a call", follow_up_note="Follow up in 3 days")


def test_pipeline_end_to_end(tmp_path):
    store = TrackerStore(tmp_path / "t.db")
    result = pipeline.run_screening(
        "Senior ML Engineer JD text",
        [FAB, STRONG],
        top_k=1,
        invite_threshold=70,  # Sam scores 78
        store=store,
    )

    # ranking: strong (all evidence valid) beats fabricator (claims dropped)
    assert [r.score.candidate_name for r in result.results] == ["Strong Sam", "Fabricating Fran"]
    strong, fran = result.results

    # the guard demoted Fran's fabricated PyTorch + AWS, lowering her must-have fraction
    assert strong.score.total_score > fran.score.total_score
    assert any("PyTorch" in f for f in fran.score.flags)
    assert any("AWS" in f for f in fran.score.flags)
    must_strong = next(c for c in strong.score.criteria if c.name == "must_have_skills")
    must_fran = next(c for c in fran.score.criteria if c.name == "must_have_skills")
    assert must_strong.raw_score == 1.0          # 3/3 evidenced
    assert round(must_fran.raw_score, 2) == 0.33  # only Python survived

    # decisions + top-K gating
    assert strong.outreach.decision == "invite"
    assert fran.outreach.decision == "reject"
    assert strong.interview_kit is not None       # top-1 gets a kit
    assert fran.interview_kit is None

    # tracker persisted both, with stages from the deterministic rules
    recs = {r.name: r for r in store.list(role="Senior ML Engineer")}
    assert recs["Strong Sam"].stage == Stage.SHORTLISTED
    assert recs["Fabricating Fran"].stage == Stage.REJECTED
    assert recs["Strong Sam"].next_action == "Schedule a call"

    # manifest + export
    assert result.manifest["counts"]["total"] == 2
    paths = export_results(result, tmp_path / "out")
    assert paths["csv"].exists()
    fran_row = next(r for r in results_table(result) if r["candidate"] == "Fabricating Fran")
    assert fran_row["missing_must_haves"] == "PyTorch; AWS"  # Docker is only nice to have
    assert (tmp_path / "out" / "drafts" / "strong_sam.md").exists()
    assert paths["manifest"].exists()
