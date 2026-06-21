"""The hallucination guard catches fabricated evidence and keeps real evidence."""

from __future__ import annotations

from recruitradar.guards import _quote_supported, _skill_in_resume, validate_evidence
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


# --- Two-stage guard: quote check OR skill-keyword-in-resume check ----------


def test_skill_keyword_stage_direct():
    # The keyword stage matches a skill name present in the resume...
    assert _skill_in_resume("PyTorch", RESUME, 85) is True
    # ...and a compound skill passes if *either* slash-separated part is present.
    assert _skill_in_resume("PyTorch / TensorFlow", RESUME, 85) is True
    # A skill genuinely absent (both parts) does not.
    assert _skill_in_resume("Rust / Golang", RESUME, 85) is False


def test_compound_skill_found_via_one_part():
    # No quote, but "PyTorch" (one half of the compound skill) is in the resume.
    matches = [_match("PyTorch / TensorFlow", quote=None)]
    validated, flags = validate_evidence(matches, RESUME)
    assert validated[0].status == "found"
    assert flags == []


def test_keyword_rescues_paraphrased_quote():
    # The LLM paraphrased instead of copying verbatim, so the quote check fails —
    # but the skill keyword "AWS" is in the resume, so the claim is kept.
    quote = "the candidate has broad AWS cloud platform expertise across teams"
    assert _quote_supported(quote, RESUME, 85) is False  # quote alone fails
    validated, flags = validate_evidence([_match("AWS", quote=quote)], RESUME)
    assert validated[0].status == "found"               # keyword rescues it
    assert flags == []


def test_absent_skill_with_bad_quote_is_dropped():
    # Neither the quote nor either keyword part is in the resume → demoted + flagged.
    matches = [_match("Rust / Golang", quote="shipped Rust microservices at scale")]
    validated, flags = validate_evidence(matches, RESUME)
    assert validated[0].status == "not_found"
    assert any("Rust" in f for f in flags)
