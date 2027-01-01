"""Resilience: a single failure (bad resume, embedding outage) must never sink
the whole batch — the run completes, the failure is flagged, and the manifest
records what degraded. Crew + embedding calls are mocked (no network)."""

from __future__ import annotations

import pytest

from recruitradar import crew, embeddings, pipeline
from recruitradar.export import draft_markdown
from recruitradar.models import (
    DraftCriterion,
    InterviewKit,
    JobCriteria,
    OutreachEmail,
    Question,
    ResumeScoreDraft,
    SkillMatch,
    TrackerGuidance,
)
from recruitradar.parsing import ParsedDocument
from recruitradar.tracker.store import Stage, TrackerStore

CRITERIA = JobCriteria(
    title="Senior ML Engineer",
    must_have_skills=["Python", "PyTorch"],
    nice_to_have_skills=["Docker"],
)

GOOD = ParsedDocument(source_file="good.pdf", guessed_name="Good Grace", text="Python and PyTorch experience.")
BAD = ParsedDocument(source_file="bad.pdf", guessed_name="Bad Bob", text="Python and PyTorch experience.")


def _ok_draft(name):
    return ResumeScoreDraft(
        candidate_name=name,
        criteria=[
            DraftCriterion(name="must_have_skills", raw_score=0.0, reasoning="llm"),
            DraftCriterion(name="experience", raw_score=0.8, reasoning="llm"),
            DraftCriterion(name="nice_to_have_skills", raw_score=0.0, reasoning="llm"),
            DraftCriterion(name="culture", raw_score=0.8, reasoning="llm"),
        ],
        skill_matches=[
            SkillMatch(skill="Python", status="found", evidence_quote="Python and PyTorch experience", confidence=0.9),
            SkillMatch(skill="PyTorch", status="found", evidence_quote="Python and PyTorch experience", confidence=0.9),
        ],
        summary=f"{name} summary",
    )


@pytest.fixture
def mock_crew_base(monkeypatch):
    """Mock everything except score_resume so each test can control failures there."""
    monkeypatch.setattr(crew, "analyze_jd", lambda jd: CRITERIA)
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
    monkeypatch.setattr(
        crew, "tracker_guidance",
        lambda s, stage: TrackerGuidance(next_action="a", follow_up_note="f"),
    )


def test_one_failed_resume_does_not_sink_batch(monkeypatch, mock_crew_base):
    def score(criteria, parsed):
        if parsed.source_file == "bad.pdf":
            raise RuntimeError("LLM exploded")
        return _ok_draft(parsed.guessed_name)

    monkeypatch.setattr(crew, "score_resume", score)

    result = pipeline.run_screening("JD", [GOOD, BAD], top_k=2)

    names = {r.score.candidate_name for r in result.results}
    assert names == {"Good Grace", "Bad Bob"}  # both survive

    bad = next(r for r in result.results if r.score.candidate_name == "Bad Bob")
    good = next(r for r in result.results if r.score.candidate_name == "Good Grace")
    assert bad.score.total_score == 0
    assert any(f.startswith("scoring-failed:") for f in bad.score.flags)
    assert good.score.total_score > 0  # the healthy resume scored normally
    assert result.manifest["counts"]["failed"] == 1
    assert bad.outreach.decision == "review"  # not a rejection
    assert bad.outreach.body == ""


def test_failed_scoring_goes_to_review_and_keeps_the_last_score(monkeypatch, mock_crew_base, tmp_path):
    store = TrackerStore(tmp_path / "t.db")
    monkeypatch.setattr(crew, "score_resume", lambda criteria, parsed: _ok_draft(parsed.guessed_name))
    pipeline.run_screening("JD", [BAD], store=store)
    first = store.list()[0]
    assert first.latest_score > 0

    def down(criteria, parsed):
        raise TimeoutError

    monkeypatch.setattr(crew, "score_resume", down)
    pipeline.run_screening("JD", [BAD], store=store)

    rec = store.list()[0]
    assert rec.stage == Stage.NEEDS_REVIEW
    assert rec.latest_score == first.latest_score
    assert "by hand" in rec.next_action


def test_unreadable_resume_is_not_sent_to_the_model(monkeypatch, mock_crew_base):
    def score(criteria, parsed):
        raise AssertionError("must not be called")

    monkeypatch.setattr(crew, "score_resume", score)
    blank = ParsedDocument(source_file="scan.pdf", guessed_name="Blank", text=" ")
    result = pipeline.run_screening("JD", [blank])
    assert result.results[0].outreach.decision == "review"
    assert "scoring-failed: ValueError" in result.results[0].score.flags


def test_tracker_note_failure_keeps_the_results(monkeypatch, mock_crew_base, tmp_path):
    def down(s, stage):
        raise ConnectionError

    monkeypatch.setattr(crew, "score_resume", lambda criteria, parsed: _ok_draft(parsed.guessed_name))
    monkeypatch.setattr(crew, "tracker_guidance", down)
    store = TrackerStore(tmp_path / "t.db")
    result = pipeline.run_screening("JD", [GOOD], store=store, invite_threshold=70)
    assert len(result.results) == 1
    assert len(store.list()) == 1
    assert "tracker-guidance-failed: ConnectionError" in result.manifest["warnings"]


def test_the_score_decides_even_if_the_email_model_disagrees(monkeypatch, mock_crew_base):
    monkeypatch.setattr(crew, "score_resume", lambda criteria, parsed: _ok_draft(parsed.guessed_name))
    monkeypatch.setattr(
        crew, "draft_outreach",
        lambda criteria, s, decision: OutreachEmail(decision="invite", subject="s", body="b"),
    )
    result = pipeline.run_screening("JD", [GOOD], invite_threshold=100, review_threshold=100)
    assert result.results[0].outreach.decision == "reject"


def test_a_score_near_the_cutoff_goes_to_a_person_without_an_email(monkeypatch, mock_crew_base, tmp_path):
    monkeypatch.setattr(crew, "score_resume", lambda criteria, parsed: _ok_draft(parsed.guessed_name))
    monkeypatch.setattr(crew, "draft_outreach", lambda *a: pytest.fail("must not draft an email"))
    store = TrackerStore(tmp_path / "t.db")
    result = pipeline.run_screening("JD", [GOOD], store=store)  # scores 78
    res = result.results[0]
    assert (res.score.total_score, res.outreach.decision, res.outreach.body) == (78, "review", "")
    assert res.interview_kit is not None  # useful to whoever decides
    assert result.manifest["decisions"] == {"invite": 0, "review": 1, "reject": 0}
    rec = store.list()[0]
    assert rec.stage == Stage.NEEDS_REVIEW and "decide" in rec.next_action
    assert rec.follow_up_note == "Must-haves not found: none."
    assert "a person needs to decide" in draft_markdown(res)


def test_empty_resume_list_is_a_clean_noop(mock_crew_base):
    result = pipeline.run_screening("JD", [], top_k=1)
    assert result.results == []
    assert result.screened_out == []
    assert result.manifest["counts"]["total"] == 0
    assert result.manifest["counts"]["failed"] == 0


def test_embedding_failure_degrades_gracefully(monkeypatch, mock_crew_base):
    monkeypatch.setattr(crew, "score_resume", lambda criteria, parsed: _ok_draft(parsed.guessed_name))

    def boom(texts, model=None):
        raise ConnectionError("embeddings down")

    monkeypatch.setattr(embeddings, "embed_texts", boom)

    # shortlist_m=1 with 2 resumes forces prefilter to actually call embed_texts.
    result = pipeline.run_screening("JD", [GOOD, BAD], top_k=2, shortlist_m=1)

    assert any(w.startswith("embedding-prefilter-failed") for w in result.manifest["warnings"])
    assert len(result.results) >= 1  # the run still completed and produced output


def _wrapped(message):
    """A provider error the way CrewAI and Instructor hand it over."""
    import litellm

    error = RuntimeError("InstructorRetryException")
    error.__cause__ = litellm.RateLimitError(message, llm_provider="groq", model="m")
    return error


def test_rate_limited_call_waits_as_long_as_the_provider_says(monkeypatch):
    waits, calls = [], []

    class FlakyCrew:
        def __init__(self, **kwargs):
            pass

        def kickoff(self):
            calls.append(1)
            if len(calls) < 3:
                raise _wrapped("Limit 8000. Please try again in 3.75s. Need more tokens?")
            return "done"

    monkeypatch.setattr(crew, "Crew", FlakyCrew)
    monkeypatch.setattr(crew.time, "sleep", waits.append)
    assert crew._kickoff(None, None) == "done"
    assert waits == [4.75, 4.75]


def test_errors_that_waiting_cannot_fix_are_raised_at_once(monkeypatch):
    class BrokenCrew:
        def __init__(self, **kwargs):
            pass

        def kickoff(self):
            raise ValueError("bad schema")

    monkeypatch.setattr(crew, "Crew", BrokenCrew)
    monkeypatch.setattr(crew.time, "sleep", lambda s: pytest.fail("must not wait"))
    with pytest.raises(ValueError):
        crew._kickoff(None, None)


def test_retry_wait_is_capped():
    assert crew._retry_wait(_wrapped("Please try again in 900.5s."), 1) == 30
    assert crew._retry_wait(_wrapped("Please try again in 2m3.5s."), 1) == 30


def test_malformed_model_output_is_tried_again():
    error = RuntimeError('GroqException - {"error":{"code":"tool_use_failed"}}')
    assert crew._retry_wait(error, 1) == 1.0
