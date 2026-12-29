"""The hallucination guard catches fabricated evidence and keeps real evidence."""

from __future__ import annotations

from recruitradar.guards import _quote_supported, validate_evidence
from recruitradar.models import SkillMatch

RESUME = """\
Priya Nair — Senior ML Engineer
Built and trained deep learning models in PyTorch for recommendation and ranking.
Deployed model services on AWS serving 20M requests per day.
"""


def _match(skill, status="found", quote=None, conf=0.9):
    return SkillMatch(skill=skill, status=status, evidence_quote=quote, confidence=conf)


def test_real_quote_is_kept():
    matches = [_match("PyTorch", quote="trained deep learning models in PyTorch")]
    validated, flags = validate_evidence(matches, RESUME)
    assert validated[0].status == "found"
    assert flags == []


def test_fabricated_quote_is_demoted_and_flagged():
    matches = [_match("Kubernetes", quote="Led a team of 200 using Kubernetes at Google")]
    validated, flags = validate_evidence(matches, RESUME)
    assert validated[0].status == "not_found"
    assert validated[0].evidence_quote is None
    assert validated[0].confidence < 0.9
    assert any("Kubernetes" in f for f in flags)


def test_found_without_quote_is_demoted():
    matches = [_match("Spark", quote=None)]
    validated, flags = validate_evidence(matches, RESUME)
    assert validated[0].status == "not_found"
    assert any("Spark" in f for f in flags)


def test_not_found_is_untouched():
    matches = [_match("Rust", status="not_found", quote=None, conf=0.0)]
    validated, flags = validate_evidence(matches, RESUME)
    assert validated[0].status == "not_found"
    assert flags == []


def test_fuzzy_tolerates_minor_noise():
    # OCR-ish noise / casing differences should still verify.
    matches = [_match("AWS", quote="deployed model services on aws serving 20m requests")]
    validated, flags = validate_evidence(matches, RESUME)
    assert validated[0].status == "found"
    assert flags == []


# --- A skill name alone is not evidence --------------------------------------


def test_skill_name_in_resume_does_not_rescue_a_fabricated_quote():
    quote = "the candidate has broad AWS cloud platform expertise across teams"
    validated, flags = validate_evidence([_match("AWS", quote=quote)], RESUME)
    assert validated[0].status == "not_found"
    assert validated[0].evidence_quote is None
    assert any("AWS" in f for f in flags)


def test_short_quote_must_match_whole_words():
    resume = "Built dashboards at Google. Shipped services in Java."
    assert _quote_supported("Go", resume, 85) is False      # inside "Google"
    assert _quote_supported("Java", resume, 85) is True
    assert _quote_supported("Java", "Wrote JavaScript apps.", 85) is False


def test_short_skill_list_quote_is_kept():
    validated, flags = validate_evidence([_match("AWS", quote="AWS")], RESUME)
    assert validated[0].status == "found"
    assert flags == []


def test_quote_across_a_line_break_is_kept():
    resume = "Deployed model services\non AWS for the ranking team."
    assert _quote_supported("model services on AWS", resume, 85) is True
