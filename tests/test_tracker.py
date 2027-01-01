"""Tracker: deterministic stage machine + store CRUD (no network)."""

from __future__ import annotations

import pytest

from recruitradar.models import CandidateScore, OutreachEmail, ScreeningResult
from recruitradar.scoring import decide
from recruitradar.tracker.stages import apply_screening, decide_outreach, decide_stage
from recruitradar.tracker.store import OutreachStatus, Stage, TrackerStore, candidate_id

ROLE = "Senior ML Engineer"


@pytest.fixture
def store(tmp_path) -> TrackerStore:
    return TrackerStore(tmp_path / "tracker.db")


def _result(name: str, score: int) -> ScreeningResult:
    return ScreeningResult(
        score=CandidateScore(
            candidate_name=name,
            source_file=f"{name}.pdf",
            total_score=score,
            criteria=[],
            skill_matches=[],
            summary="ok",
        ),
        interview_kit=None,
        outreach=OutreachEmail(
            decision=decide(score), subject="s", body="" if decide(score) == "review" else "b"
        ),
    )


# --- pure decision functions ---


def test_decide_stage_thresholds():
    assert decide_stage(82, None)[0] == Stage.SHORTLISTED
    assert decide_stage(40, None)[0] == Stage.REJECTED
    assert [decide(s) for s in (59, 60, 79, 80)] == ["reject", "review", "review", "invite"]
    assert decide_stage(60, None)[0] == decide_stage(79, None)[0] == Stage.NEEDS_REVIEW
    # the same number twice means no band
    assert [decide(s, 70, 70) for s in (69, 70)] == ["reject", "invite"]


def test_manual_stage_is_sticky():
    stage, reason = decide_stage(95, Stage.INTERVIEWING)
    assert stage == Stage.INTERVIEWING
    assert "preserved" in reason


def test_decide_outreach():
    assert decide_outreach(Stage.SHORTLISTED, None) == OutreachStatus.INVITE_DRAFTED
    assert decide_outreach(Stage.REJECTED, None) == OutreachStatus.NOT_CONTACTED
    # progressed outreach is never downgraded
    assert decide_outreach(Stage.SHORTLISTED, OutreachStatus.SCHEDULED) == OutreachStatus.SCHEDULED


# --- apply_screening + store ---


def test_apply_creates_record(store):
    rec = apply_screening(store, ROLE, _result("Priya Nair", 88), next_action="Schedule a call")
    assert rec.id == candidate_id(ROLE, "Priya Nair")
    assert rec.stage == Stage.SHORTLISTED
    assert rec.outreach_status == OutreachStatus.INVITE_DRAFTED
    assert rec.latest_score == 88
    assert rec.next_action == "Schedule a call"
    assert len(rec.history()) == 1  # None -> SHORTLISTED


def test_rerun_updates_score_and_keeps_one_record(store):
    apply_screening(store, ROLE, _result("Wei Zhang", 55))
    apply_screening(store, ROLE, _result("Wei Zhang", 82))  # improved resume
    recs = store.list(role=ROLE)
    assert len(recs) == 1
    assert recs[0].latest_score == 82
    assert recs[0].stage == Stage.SHORTLISTED  # flipped reject -> shortlist
    assert len(recs[0].history()) == 2


def test_rerun_preserves_manual_interview_stage(store):
    rid = candidate_id(ROLE, "Dana Owens")
    apply_screening(store, ROLE, _result("Dana Owens", 75))
    store.set_stage(rid, Stage.INTERVIEWING, "recruiter advanced")
    # a re-run with a lower score must not drag her back to reject
    apply_screening(store, ROLE, _result("Dana Owens", 30))
    assert store.get(rid).stage == Stage.INTERVIEWING


@pytest.mark.parametrize("chosen", [Stage.SHORTLISTED, Stage.REJECTED])
def test_a_persons_decision_after_review_survives_a_rerun(store, chosen):
    rid = candidate_id(ROLE, "Dana Owens")
    assert apply_screening(store, ROLE, _result("Dana Owens", 68)).stage == Stage.NEEDS_REVIEW
    store.set_stage(rid, chosen, "manual update via UI")
    for score in (68, 30, 95):
        assert apply_screening(store, ROLE, _result("Dana Owens", score)).stage == chosen


def test_an_automatic_stage_still_follows_the_score(store):
    stages = [apply_screening(store, ROLE, _result("Wei Zhang", s)).stage for s in (85, 65, 40, 90)]
    assert stages == [Stage.SHORTLISTED, Stage.NEEDS_REVIEW, Stage.REJECTED, Stage.SHORTLISTED]


def test_a_drafted_invite_is_withdrawn_when_the_score_falls_into_review(store):
    assert apply_screening(store, ROLE, _result("Wei Zhang", 85)).outreach_status == OutreachStatus.INVITE_DRAFTED
    assert apply_screening(store, ROLE, _result("Wei Zhang", 65)).outreach_status == OutreachStatus.NOT_CONTACTED


def test_set_outreach(store):
    rid = candidate_id(ROLE, "Marcus Bell")
    apply_screening(store, ROLE, _result("Marcus Bell", 80))
    store.set_outreach(rid, OutreachStatus.REPLIED)
    assert store.get(rid).outreach_status == OutreachStatus.REPLIED
