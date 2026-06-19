"""Hallucination guard.

For every skill the scorer claims a candidate *has*, it must cite a verbatim quote
from the resume. This module verifies that quote actually exists in the parsed text
(fuzzy substring, tolerant of OCR noise/whitespace). Unverifiable claims are demoted
to ``not_found`` and flagged — the model literally cannot credit a skill the resume
doesn't support. This is a *transformation* (drop + flag), not a pass/fail retry,
which is exactly why it lives here as a deterministic step rather than as a CrewAI
guardrail.
"""

from __future__ import annotations

from rapidfuzz import fuzz

from .config import EVIDENCE_FUZZ_THRESHOLD
from .models import SkillMatch


def _quote_supported(quote: str, resume_text: str, threshold: float) -> bool:
    quote = (quote or "").strip()
    if len(quote) < 4:
        return False
    return fuzz.partial_ratio(quote.lower(), resume_text.lower()) >= threshold


def validate_evidence(
    skill_matches: list[SkillMatch],
    resume_text: str,
    threshold: float = EVIDENCE_FUZZ_THRESHOLD,
) -> tuple[list[SkillMatch], list[str]]:
    """Return (validated_matches, flags). Unsupported ``found`` claims are demoted."""
    validated: list[SkillMatch] = []
    flags: list[str] = []

    for m in skill_matches:
        if m.status == "found":
            if _quote_supported(m.evidence_quote or "", resume_text, threshold):
                validated.append(m)
            else:
                flags.append(f"unverified-claim-dropped: {m.skill}")
                validated.append(
                    m.model_copy(
                        update={
                            "status": "not_found",
                            "evidence_quote": None,
                            "evidence_location": None,
                            "confidence": round(m.confidence * 0.3, 3),
                        }
                    )
                )
        else:
            validated.append(m)

    return validated, flags
