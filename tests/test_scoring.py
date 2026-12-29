"""Scoring is deterministic, exact, and reproducible."""

from __future__ import annotations

from recruitradar.models import DraftCriterion, ResumeScoreDraft
from recruitradar.scoring import aggregate

WEIGHTS = {
    "must_have_skills": 0.50,
    "experience": 0.25,
    "nice_to_have_skills": 0.15,
    "culture": 0.10,
}


def _draft(scores: dict[str, float]) -> ResumeScoreDraft:
    return ResumeScoreDraft(
        candidate_name="Test",
        criteria=[DraftCriterion(name=n, raw_score=s, reasoning="r") for n, s in scores.items()],
        skill_matches=[],
        summary="s",
    )


def test_exact_weighted_total():
    # 100*(0.5*1 + 0.25*0.8 + 0.15*0 + 0.10*0.5) = 75
    total, rows = aggregate(
        WEIGHTS,
        _draft({"must_have_skills": 1.0, "experience": 0.8, "nice_to_have_skills": 0.0, "culture": 0.5}),
    )
    assert total == 75
    assert {r.name for r in rows} == set(WEIGHTS)
    # contributions roughly reconstruct the total
    assert round(sum(r.contribution for r in rows)) == 75


def test_reproducible():
    d = _draft({"must_have_skills": 0.7, "experience": 0.6, "nice_to_have_skills": 0.4, "culture": 0.9})
    assert aggregate(WEIGHTS, d)[0] == aggregate(WEIGHTS, d)[0]


def test_missing_criterion_scores_zero():
    # 'culture' omitted by the LLM -> treated as 0, not skipped.
    total, rows = aggregate(
        WEIGHTS,
        _draft({"must_have_skills": 1.0, "experience": 1.0, "nice_to_have_skills": 1.0}),
    )
    culture = next(r for r in rows if r.name == "culture")
    assert culture.raw_score == 0.0
    assert culture.reasoning == "not assessed"
    assert total == 90  # 100*(0.5+0.25+0.15+0)


def test_weights_are_normalized():
    # Unnormalized weights (sum=2.0) must give the same result as normalized.
    doubled = {k: v * 2 for k, v in WEIGHTS.items()}
    d = _draft({"must_have_skills": 1.0, "experience": 0.8, "nice_to_have_skills": 0.0, "culture": 0.5})
    assert aggregate(doubled, d)[0] == aggregate(WEIGHTS, d)[0] == 75


def test_perfect_and_zero_bounds():
    full = _draft({k: 1.0 for k in WEIGHTS})
    none = _draft({k: 0.0 for k in WEIGHTS})
    assert aggregate(WEIGHTS, full)[0] == 100
    assert aggregate(WEIGHTS, none)[0] == 0


def _match(skill, status="found"):
    from recruitradar.models import SkillMatch

    return SkillMatch(skill=skill, status=status, evidence_quote="q", confidence=0.9)


def test_similar_skill_names_do_not_count_as_evidence():
    from recruitradar.pipeline import _skill_fraction

    assert _skill_fraction(["Java"], [_match("Java", "not_found"), _match("JavaScript")]) == 0.0
    assert _skill_fraction(["Java"], [_match("JavaScript")]) == 0.0
    assert _skill_fraction(["C"], [_match("C++")]) == 0.0


def test_reworded_skill_names_still_count():
    from recruitradar.pipeline import _skill_fraction

    assert _skill_fraction(["Cloud (AWS or GCP)"], [_match("AWS")]) == 1.0
    assert _skill_fraction(["python"], [_match("Python programming")]) == 1.0
