"""Tracker: deterministic stage machine + store CRUD (no network)."""

from __future__ import annotations

import pytest

from recruitradar.models import CandidateScore, OutreachEmail, ScreeningResult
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
            decision="invite" if score >= 70 else "reject", subject="s", body="b"
        ),
    )


# --- pure decision functions ---


def test_decide_stage_thresholds():
    assert decide_stage(82, None)[0] == Stage.SHORTLISTED
    assert decide_stage(40, None)[0] == Stage.REJECTED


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
    apply_screening(store, ROLE, _result("Wei Zhang", 72))  # improved resume
    recs = store.list(role=ROLE)
    assert len(recs) == 1
    assert recs[0].latest_score == 72
    assert recs[0].stage == Stage.SHORTLISTED  # flipped reject -> shortlist
    assert len(recs[0].history()) == 2


def test_rerun_preserves_manual_interview_stage(store):
    rid = candidate_id(ROLE, "Dana Owens")
    apply_screening(store, ROLE, _result("Dana Owens", 75))
    store.set_stage(rid, Stage.INTERVIEWING, "recruiter advanced")
    # a re-run with a lower score must not drag her back to reject
    apply_screening(store, ROLE, _result("Dana Owens", 30))
    assert store.get(rid).stage == Stage.INTERVIEWING


def test_set_outreach(store):
    rid = candidate_id(ROLE, "Marcus Bell")
    apply_screening(store, ROLE, _result("Marcus Bell", 80))
    store.set_outreach(rid, OutreachStatus.REPLIED)
    assert store.get(rid).outreach_status == OutreachStatus.REPLIED
