"""Persistent candidate-journey store (SQLite via SQLModel).

State survives across screening runs: each candidate has a pipeline `stage`, an
`outreach_status`, an LLM-authored `next_action`/`follow_up_note`, and a JSON history
of stage transitions. Stage *transitions* are decided by the deterministic state
machine in `stages.py`; this module only persists records.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from pydantic import BaseModel
from sqlmodel import Field, Session, SQLModel, create_engine, select


def _now() -> datetime:
    return datetime.now(UTC)


class Stage(str, Enum):
    SCREENED = "screened"
    NEEDS_REVIEW = "needs_review"  # scoring failed or the score is near the cutoff; a person decides
    SHORTLISTED = "shortlisted"
    INTERVIEWING = "interviewing"
    OFFER = "offer"
    HIRED = "hired"
    REJECTED = "rejected"
    ON_HOLD = "on_hold"


class OutreachStatus(str, Enum):
    NOT_CONTACTED = "not_contacted"
    INVITE_DRAFTED = "invite_drafted"
    INVITED = "invited"
    REPLIED = "replied"
    SCHEDULED = "scheduled"
    DECLINED = "declined"


class StageTransition(BaseModel):
    """One entry in a candidate's stage history (serialized into `history_json`)."""

    from_stage: Stage | None
    to_stage: Stage
    reason: str
    at: datetime


def candidate_id(role: str, name: str) -> str:
    """Stable id so re-running a role updates the same record instead of duplicating."""

    def slug(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")

    return f"{slug(role)}:{slug(name)}"


class CandidateRecord(SQLModel, table=True):
    __tablename__ = "candidate_records"
    __table_args__ = {"extend_existing": True}

    id: str = Field(primary_key=True)
    name: str
    source_file: str
    role: str
    latest_score: int = 0
    stage: Stage = Stage.SCREENED
    outreach_status: OutreachStatus = OutreachStatus.NOT_CONTACTED
    next_action: str = ""
    follow_up_note: str = ""
    history_json: str = "[]"
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    # --- history helpers ---
    def history(self) -> list[StageTransition]:
        return [StageTransition.model_validate(x) for x in json.loads(self.history_json)]

    def append_transition(self, t: StageTransition) -> None:
        hist = json.loads(self.history_json)
        hist.append(json.loads(t.model_dump_json()))
        self.history_json = json.dumps(hist)


class TrackerStore:
    """Thin CRUD wrapper around a SQLite database of candidate records."""

    def __init__(self, db_path: str | Path):
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        SQLModel.metadata.create_all(self.engine)

    # --- reads ---
    def get(self, record_id: str) -> CandidateRecord | None:
        with Session(self.engine) as s:
            return s.get(CandidateRecord, record_id)

    def list(self, role: str | None = None) -> list[CandidateRecord]:
        with Session(self.engine) as s:
            stmt = select(CandidateRecord)
            if role is not None:
                stmt = stmt.where(CandidateRecord.role == role)
            return list(s.exec(stmt).all())

    # --- writes ---
    def save(self, record: CandidateRecord) -> CandidateRecord:
        record.updated_at = _now()
        with Session(self.engine) as s:
            merged = s.merge(record)
            s.commit()
            s.refresh(merged)
            return merged

    def set_stage(self, record_id: str, stage: Stage, reason: str) -> CandidateRecord | None:
        rec = self.get(record_id)
        if rec is None:
            return None
        rec.append_transition(
            StageTransition(from_stage=rec.stage, to_stage=stage, reason=reason, at=_now())
        )
        rec.stage = stage
        return self.save(rec)

    def set_outreach(self, record_id: str, status: OutreachStatus) -> CandidateRecord | None:
        rec = self.get(record_id)
        if rec is None:
            return None
        rec.outreach_status = status
        return self.save(rec)
