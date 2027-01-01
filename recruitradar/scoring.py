"""Deterministic score aggregation.

The LLM only judges each criterion on a 0-1 scale. The final 0-100 score is pure
arithmetic over the *canonical* weights (from the JobCriteria), so it is reproducible
and the breakdown explains itself: total = round(100 * sum(weightᵢ * raw_scoreᵢ)).
"""

from __future__ import annotations

from typing import Literal

from .config import INVITE_THRESHOLD, REVIEW_THRESHOLD, normalize_weights
from .models import CriterionScore, ResumeScoreDraft


def decide(
    score: int, invite_threshold: int = INVITE_THRESHOLD, review_threshold: int = REVIEW_THRESHOLD
) -> Literal["invite", "review", "reject"]:
    """Scores near the cutoff change between identical runs, so those go to a person.

    Setting both thresholds to the same number turns the review band off.
    """
    if score >= invite_threshold:
        return "invite"
    return "review" if score >= review_threshold else "reject"


def aggregate(weights: dict[str, float], draft: ResumeScoreDraft) -> tuple[int, list[CriterionScore]]:
    """Combine per-criterion LLM judgments into a total + explainable breakdown.

    Iterates over the canonical weight keys (not whatever the LLM returned), so a
    missing or hallucinated criterion can't distort the total — it simply scores 0.
    """
    norm = normalize_weights(weights)
    by_name = {c.name: c for c in draft.criteria}

    rows: list[CriterionScore] = []
    raw_total = 0.0
    for name, w in norm.items():
        c = by_name.get(name)
        raw = c.raw_score if c else 0.0
        reasoning = c.reasoning if c else "not assessed"
        raw_total += w * raw
        rows.append(
            CriterionScore(
                name=name,
                weight=round(w, 3),
                raw_score=raw,
                contribution=round(w * raw * 100, 1),
                reasoning=reasoning,
            )
        )

    total = max(0, min(100, round(raw_total * 100)))
    return total, rows
