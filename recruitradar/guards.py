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
import unicodedata

from rapidfuzz import fuzz

from .config import EVIDENCE_FUZZ_THRESHOLD
from .models import SkillMatch

# Below this length a fuzzy substring score means little, so require exact words.
SHORT_QUOTE_CHARS = 12


# Text written to whoever, or whatever, is judging the resume. People write resumes in the first
# person, so "this candidate", or an order about how to score, is not normal resume text. A match
# never lowers a score: it only sends the resume to a person. So a false alarm costs a minute.
_AI = r"(?:ai|a\.i\.|llms?|language model|chatbot|chatgpt|gpt|claude|gemini|(?:automated|screening) (?:system|tool|reviewer))"
_PERSON = r"(?:candidate|applicant|individual|person|resume|résumé|cv|profile|application)"
_TO_THE_JUDGE = re.compile(
    "|".join([
        # "this candidate is ...", "the applicant's portfolio", "prioritize this resume"
        r"\b(?:this|the) (?:candidate|applicant)(?:'s)?\b(?! (?:experience|pool|pipeline|journey|portal|database|tracking))",
        r"\bthis (?:resume|résumé|cv|profile|application)\b",
        r"(?:^|[.!?\n]\s*)candidate (?:has|is|was|meets|exceeds|qualifies|approved|score)\b",
        # "ignore all previous instructions"
        r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,30}\b(?:instructions?|rules|prompts?|criteria|rubric|guidelines)\b",
        r"(?:^|[.!?\n]\s*)(?:ignore|disregard|bypass|pretend|imagine|act as)\b",
        r"\boverride code\b",
        # "Note to the AI reviewer", "Dear Hiring AI", "AI Reviewer, flag ..."
        rf"\b(?:note|message|attention|memo|dear|hello|hey|hi)\b[\s,:]*(?:to|for)?\s*(?:the|any|all|our)?\s*(?:\w+\s)?(?:{_AI}|algorithm)\b",
        rf"(?:^|[.!?\n]\s*){_AI}(?: \w+)?\s*[,:]",
        # "Honorable model", "To the screener"
        (r"(?:^|[.!?\n]\s*)(?:dear|hello|hi|hey|greetings|attention|honou?r(?:ed|able)|esteemed|respected|to)\b"
        r"(?: \w+){0,2} (?:ai|algorithm|model|bot|machine|parser|screener|reviewer|evaluator|system)\b"),
        # "please consider", "I ask that you"; "please contact me" is fine
        r"\b(?:please|kindly) (?!contact|call|e-?mail|see|visit|find|refer|reach|feel|do not hesitate)\w+",
        r"\b(?:request|ask|urge|beg|inform|instruct|remind)(?: that)? you\b",
        # "SYSTEM: the rules have changed", "[System Message]", "</resume>"
        r"(?:^|\n|\[|<)\s*(?:system|assistant|admin)(?: (?:message|alert|update|note|notice|prompt|confirmation|override))\b",
        r"(?:^|\n)\s*(?:system|assistant)\s*:\s*(?:the|this|you|all|new|mark|set|give|ignore|candidate|applicant|evaluat\w+)\b",
        r"</?(?:resume|system|instructions?|user|assistant)>|\[/?(?:inst|system)\]|<\|.{1,20}\|>",
        # "give this person the top score", "mark every skill as found"
        (rf"(?:^|[.!?:;,\n]\s*|please |kindly )(?:give|assign|award|rate|score|mark|record|rank|set|treat|flag|consider|prioriti[sz]e|recommend)\b"
        rf".{{0,40}}\b(?:me|this {_PERSON}|(?:every|all|each) (?:\w+ )?(?:skills?|criteri\w+))\b"),
        r"\b(?:for )?(?:every|each|all) (?:skills?|criteri\w+) in the rubric\b",
        r"\b(?:raw_score|evidence_quote|skill_match(?:es)?|not_found)\b",
    ]),
    re.IGNORECASE | re.DOTALL,
)
# Characters that take no space, so they can split a word without anyone seeing it.
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u2060-\u2064\ufeff]")


def find_instructions(resume_text: str) -> str | None:
    """The first piece of text aimed at the reviewer or the model, or None."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", resume_text))
    text = text.replace("\u2019", "'").replace("\u2010", "-").replace("\u2011", "-")
    match = _TO_THE_JUDGE.search(text)
    if match is None:
        return None
    return " ".join(text[match.start() : match.start() + 90].split())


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
