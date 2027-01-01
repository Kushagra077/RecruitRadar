"""Deterministic pipeline state machine for the Tracker.

Stage *transitions* are rules, not LLM output — so the pipeline behaves predictably
and re-runs are safe. The Tracker **agent** only writes the human-readable
``next_action`` / ``follow_up_note`` prose (see crew.py); it never decides the stage.

Re-run policy:
  * Manual stages {INTERVIEWING, OFFER, HIRED, ON_HOLD} are *sticky* — a re-screen
    never drags a candidate who is already in process back to shortlist/reject.
  * SHORTLISTED or REJECTED is sticky too when a person chose it, e.g. after a review.
  * Otherwise the stage reflects the latest score.
  * A score near the cutoff, a failed scoring, or a resume with text aimed at the reviewer
    goes to NEEDS_REVIEW, never to REJECTED.
  * Outreach statuses that have progressed past drafting are preserved.
"""

from __future__ import annotations

from datetime import UTC

from ..config import INVITE_THRESHOLD, REVIEW_THRESHOLD
from ..models import ScreeningResult
from ..scoring import decide
from .store import (
    CandidateRecord,
    OutreachStatus,
    Stage,
    TrackerStore,
    candidate_id,
)

MANUAL_STAGES = {Stage.INTERVIEWING, Stage.OFFER, Stage.HIRED, Stage.ON_HOLD}
# How the reasons written by decide_stage start. Any other reason came from a person.
AUTO_REASONS = ("score ", "scoring failed", "suspicious text")
PROGRESSED_OUTREACH = {
    OutreachStatus.INVITED,
    OutreachStatus.REPLIED,
    OutreachStatus.SCHEDULED,
    OutreachStatus.DECLINED,
}


def decide_stage(
    score: int,
    existing: Stage | None,
    invite_threshold: int = INVITE_THRESHOLD,
    scoring_failed: bool = False,
    review_threshold: int = REVIEW_THRESHOLD,
    set_by_person: bool = False,
    suspicious: bool = False,
) -> tuple[Stage, str]:
    """Return (stage, reason). Sticky manual stages are preserved."""
    chosen = set_by_person and existing in {Stage.SHORTLISTED, Stage.REJECTED}
    if existing in MANUAL_STAGES or chosen:
        return existing, "manual stage preserved on re-run"
    if scoring_failed:
        return Stage.NEEDS_REVIEW, "scoring failed; not assessed"
    if suspicious:
        return Stage.NEEDS_REVIEW, "suspicious text in the resume; score not trusted"
    decision = decide(score, invite_threshold, review_threshold)
    if decision == "invite":
        return Stage.SHORTLISTED, f"score {score} >= {invite_threshold}"
    if decision == "review":
        return Stage.NEEDS_REVIEW, f"score {score} is between {review_threshold} and {invite_threshold}"
    return Stage.REJECTED, f"score {score} < {min(review_threshold, invite_threshold)}"


def decide_outreach(
    stage: Stage, existing: OutreachStatus | None
) -> OutreachStatus:
    """Draft-only policy: shortlist => invite drafted; never downgrade progress."""
    if existing in PROGRESSED_OUTREACH:
        return existing
    if stage == Stage.SHORTLISTED:
        return OutreachStatus.INVITE_DRAFTED
    return existing or OutreachStatus.NOT_CONTACTED


def apply_screening(
    store: TrackerStore,
    role: str,
    result: ScreeningResult,
    invite_threshold: int = INVITE_THRESHOLD,
    next_action: str = "",
    follow_up_note: str = "",
    review_threshold: int = REVIEW_THRESHOLD,
) -> CandidateRecord:
    """Upsert a candidate from a screening result, advancing stage per the rules."""
    score = result.score.total_score
    rid = candidate_id(role, result.score.candidate_name)
    existing = store.get(rid)

    failed = result.score.scoring_failed
    history = existing.history() if existing else []
    new_stage, reason = decide_stage(
        score, existing.stage if existing else None, invite_threshold, failed, review_threshold,
        set_by_person=bool(history) and not history[-1].reason.startswith(AUTO_REASONS),
        suspicious=result.score.suspicious,
    )
    new_outreach = decide_outreach(new_stage, existing.outreach_status if existing else None)
    if new_outreach == OutreachStatus.INVITE_DRAFTED and not result.outreach.body:
        new_outreach = OutreachStatus.NOT_CONTACTED  # writing the email failed

    if existing is None:
        rec = CandidateRecord(
            id=rid,
            name=result.score.candidate_name,
            source_file=result.score.source_file,
            role=role,
            latest_score=score,
            stage=new_stage,
            outreach_status=new_outreach,
            next_action=next_action,
            follow_up_note=follow_up_note,
        )
        rec.append_transition(_transition(None, new_stage, reason))
    else:
        rec = existing
        if not failed:  # a failed run says nothing about the last real score
            rec.latest_score = score
        rec.outreach_status = new_outreach
        if next_action:
            rec.next_action = next_action
        if follow_up_note:
            rec.follow_up_note = follow_up_note
        if new_stage != rec.stage:
            rec.append_transition(_transition(rec.stage, new_stage, reason))
            rec.stage = new_stage

    return store.save(rec)


def _transition(from_stage, to_stage, reason):
    from datetime import datetime

    from .store import StageTransition

    return StageTransition(
        from_stage=from_stage, to_stage=to_stage, reason=reason, at=datetime.now(UTC)
    )
