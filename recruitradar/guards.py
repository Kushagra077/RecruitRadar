"""Evidence check.

For every skill the scorer claims a candidate *has*, it must cite a verbatim quote
from the resume. This module verifies that the quote actually exists in the parsed
text: fuzzy substring for longer quotes (tolerant of OCR noise and line breaks),
exact whole words for short ones. Claims that fail are demoted to ``not_found``
and flagged. This is a *transformation* (drop + flag), not a pass/fail retry,
which is why it is a deterministic step rather than a CrewAI guardrail.

Limit: the check proves the quote is in the resume, not that the quote shows the
skill. A real but unrelated sentence still passes, so a person should review.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from .config import EVIDENCE_FUZZ_THRESHOLD
from .models import SkillMatch


# Below this length a fuzzy substring score means little, so require exact words.
SHORT_QUOTE_CHARS = 12


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _quote_supported(quote: str, resume_text: str, threshold: float) -> bool:
    quote = _normalize(quote or "")
    if not quote:
        return False
    text = _normalize(resume_text)
    if len(quote) < SHORT_QUOTE_CHARS:
        # Whole words only: "Go" must not match inside "Google".
        return re.search(rf"(?<![\w+#]){re.escape(quote)}(?![\w+#])", text) is not None
    return fuzz.partial_ratio(quote, text) >= threshold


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
