"""End-to-end orchestration: parse -> pre-filter -> score -> generate -> track -> export.

The score is assembled deterministically here:
  * the must/nice skill criteria are recomputed from the *evidence-validated* matches
    (so a fabricated skill the guard drops directly lowers the score),
  * experience/culture keep the LLM's judgment,
  * the total is the weighted sum from `scoring.aggregate`.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel

from . import crew
from .config import (
    DEFAULT_WEIGHTS,
    EMBEDDING_MODEL,
    FAST_MODEL,
    INVITE_THRESHOLD,
    MAX_CONCURRENCY,
    REASONING_MODEL,
    REVIEW_THRESHOLD,
    SHORTLIST_M,
    TOP_K,
)
from .embeddings import prefilter
from .guards import find_instructions, validate_evidence
from .models import (
    CandidateScore,
    DraftCriterion,
    JobCriteria,
    OutreachEmail,
    ResumeScoreDraft,
    ScreeningResult,
)
from .observability import init_observability, traceable
from .parsing import ParsedDocument, parse_document, safe_parse_document
from .scoring import aggregate, decide
from .tracker.stages import apply_screening
from .tracker.store import TrackerStore
from .usage import UsageCounter

Progress = Callable[[str, float], None]


class PipelineResult(BaseModel):
    role: str
    criteria: JobCriteria
    results: list[ScreeningResult]  # ranked, best first
    screened_out: list[str]         # filtered by the embedding pre-filter
    manifest: dict


def _emit(progress: Progress | None, label: str, frac: float) -> None:
    if progress:
        progress(label, frac)


def missing_skills(job_skills: list[str], matches) -> list[str]:
    """The JD skills without *validated* evidence.

    A claim about exactly this skill decides it. Otherwise a found skill counts when
    one name contains the other as whole words ("AWS" and "Cloud (AWS or GCP)"), so
    "JavaScript" is never evidence of "Java".
    """
    status = {m.skill.strip().lower(): m.status for m in matches}
    found = [name for name, s in status.items() if s == "found"]

    def evidenced(skill: str) -> bool:
        skill = skill.strip().lower()
        if skill in status:
            return status[skill] == "found"
        return any(_has_words(skill, f) or _has_words(f, skill) for f in found)

    return [s for s in job_skills if not evidenced(s)]


def _skill_fraction(job_skills: list[str], matches) -> float:
    if not job_skills:
        return 0.0
    return 1 - len(missing_skills(job_skills, matches)) / len(job_skills)


def _has_words(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![\w+#]){re.escape(phrase)}(?![\w+#])", text) is not None


def build_candidate_score(
    criteria: JobCriteria,
    draft: ResumeScoreDraft,
    parsed: ParsedDocument,
    weights: dict[str, float],
) -> CandidateScore:
    """Apply the hallucination guard, recompute skill criteria, aggregate the total."""
    validated, guard_flags = validate_evidence(draft.skill_matches, parsed.text)
    if aimed_at_reviewer := find_instructions(parsed.text):
        guard_flags.append(f'text-for-reviewer: "{aimed_at_reviewer}"')

    by_name = {c.name: c for c in draft.criteria}
    must_frac = _skill_fraction(criteria.must_have_skills, validated)
    nice_frac = _skill_fraction(criteria.nice_to_have_skills, validated)

    def llm_raw(name: str) -> float:
        c = by_name.get(name)
        return c.raw_score if c else 0.0

    def llm_reason(name: str) -> str:
        c = by_name.get(name)
        return c.reasoning if c else "not assessed"

    final_criteria = [
        DraftCriterion(
            name="must_have_skills",
            raw_score=must_frac,
            reasoning=f"{round(must_frac * 100)}% of must-have skills evidenced in the resume",
        ),
        DraftCriterion(name="experience", raw_score=llm_raw("experience"), reasoning=llm_reason("experience")),
        DraftCriterion(
            name="nice_to_have_skills",
            raw_score=nice_frac,
            reasoning=f"{round(nice_frac * 100)}% of nice-to-have skills evidenced",
        ),
        DraftCriterion(name="culture", raw_score=llm_raw("culture"), reasoning=llm_reason("culture")),
    ]
    draft2 = draft.model_copy(update={"criteria": final_criteria, "skill_matches": validated})
    total, rows = aggregate(weights, draft2)

    return CandidateScore(
        candidate_name=draft.candidate_name or parsed.guessed_name,
        source_file=parsed.source_file,
        total_score=total,
        criteria=rows,
        skill_matches=validated,
        summary=draft.summary,
        flags=sorted({*parsed.flags, *guard_flags}),
    )


def _zero_draft(name: str) -> ResumeScoreDraft:
    """A blank draft for a resume the scorer couldn't process — yields a 0 score
    with the standard four-criterion shape so a failed candidate renders normally."""
    return ResumeScoreDraft(
        candidate_name=name,
        criteria=[
            DraftCriterion(name=n, raw_score=0.0, reasoning="not assessed (scoring failed)")
            for n in ("must_have_skills", "experience", "nice_to_have_skills", "culture")
        ],
        skill_matches=[],
        summary="Scoring failed for this candidate; needs manual review.",
    )


def _concurrent(fn, items: list, max_workers: int, progress: Progress | None, label: str) -> list:
    out: list = [None] * len(items)
    if not items:
        return out
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(fn, item): i for i, item in enumerate(items)}
        for done, fut in enumerate(as_completed(futs), 1):
            try:
                out[futs[fut]] = fut.result()
            except Exception:  # noqa: BLE001 — last-resort net; workers handle their own errors
                out[futs[fut]] = None  # one unexpected failure can't sink the whole batch
            _emit(progress, label, done / len(items))
    return out


@traceable(name="recruitradar.screening", run_type="chain")
def run_screening(jd_text: str, resumes: list[ParsedDocument], **options) -> PipelineResult:
    """Screen the resumes. See ``_screen`` for the options."""
    with UsageCounter() as usage:
        result = _screen(jd_text, resumes, **options)
    result.manifest["usage"] = usage.summary()
    return result


def _screen(
    jd_text: str,
    resumes: list[ParsedDocument],
    *,
    role: str | None = None,
    top_k: int = TOP_K,
    shortlist_m: int = SHORTLIST_M,
    invite_threshold: int = INVITE_THRESHOLD,
    review_threshold: int = REVIEW_THRESHOLD,
    weights: dict[str, float] | None = None,
    store: TrackerStore | None = None,
    progress: Progress | None = None,
) -> PipelineResult:
    init_observability()
    started = time.time()
    warnings: list[str] = []

    # 1) JD analysis ------------------------------------------------------
    _emit(progress, "Analyzing job description", 0.05)
    criteria = crew.analyze_jd(jd_text)
    role = role or criteria.title
    weights = weights or DEFAULT_WEIGHTS

    # 2) Embedding pre-filter --------------------------------------------
    _emit(progress, "Pre-filtering resumes", 0.15)
    by_file = {r.source_file: r for r in resumes}
    if not EMBEDDING_MODEL and len(resumes) > shortlist_m:
        # Nothing to rank them with, and dropping some unread would be arbitrary.
        warnings.append("embedding-prefilter-off: every resume was scored")
        shortlist_m = len(resumes)
    try:
        ranked = prefilter(jd_text, [(r.source_file, r.text) for r in resumes], top_m=shortlist_m, model=EMBEDDING_MODEL)
    except Exception as e:  # noqa: BLE001 — embedding outage shouldn't abort the run
        warnings.append(f"embedding-prefilter-failed: {type(e).__name__}")
        ranked = [(r.source_file, 0.0) for r in resumes[:shortlist_m]]  # degrade: keep input order
    shortlist = [by_file[k] for k, _ in ranked]
    shortlist_files = {r.source_file for r in shortlist}
    screened_out = [r.guessed_name for r in resumes if r.source_file not in shortlist_files]

    # 3) Score the shortlist (concurrent) --------------------------------
    _emit(progress, "Scoring resumes", 0.2)

    def _score(parsed: ParsedDocument):
        try:
            if not parsed.text.strip():
                raise ValueError("no readable text in the resume")
            draft = crew.score_resume(criteria, parsed)
            return build_candidate_score(criteria, draft, parsed, weights)
        except Exception as e:  # noqa: BLE001 — one bad resume must not sink the batch
            cs = build_candidate_score(criteria, _zero_draft(parsed.guessed_name), parsed, weights)
            return cs.model_copy(update={"flags": sorted({*cs.flags, f"scoring-failed: {type(e).__name__}"})})

    scores = [x for x in _concurrent(_score, shortlist, MAX_CONCURRENCY, progress, "Scoring resumes") if x is not None]
    scores.sort(key=lambda s: s.total_score, reverse=True)

    # 4) Generate interview kits (top-K) + outreach (all) ----------------
    _emit(progress, "Generating interview kits & outreach", 0.6)
    top_k_files = {s.source_file for s in scores[:top_k]}

    def _generate(score: CandidateScore):
        if score.scoring_failed:
            # Nothing is known about this candidate, so draft nothing.
            outreach = OutreachEmail(decision="review", subject="", body="")
            return ScreeningResult(score=score, outreach=outreach)
        decision = "review" if score.suspicious else decide(score.total_score, invite_threshold, review_threshold)
        try:
            if decision == "review":  # no email until a person has decided
                outreach = OutreachEmail(decision=decision, subject="", body="")
            else:
                outreach = crew.draft_outreach(criteria, score, decision)
                # The score decides, even if the model wrote something else in this field.
                outreach = outreach.model_copy(update={"decision": decision})
        except Exception as e:  # noqa: BLE001 — fall back to an empty draft, never crash
            outreach = OutreachEmail(
                decision=decision, subject=f"Regarding the {role} role", body="",
                personalization_notes=[f"outreach-failed: {type(e).__name__}"],
            )
        try:
            kit = crew.design_interview(criteria, score) if score.source_file in top_k_files else None
        except Exception:  # noqa: BLE001 — interview kit is optional; skip on failure
            kit = None
        return ScreeningResult(score=score, interview_kit=kit, outreach=outreach)

    results = [x for x in _concurrent(_generate, scores, MAX_CONCURRENCY, progress, "Generating") if x is not None]

    # 5) Tracker: guidance + persist (sequential; writes to SQLite) ------
    _emit(progress, "Updating candidate tracker", 0.9)
    if store is not None:
        for res in results:
            next_action, follow_up_note = "", ""
            if res.score.scoring_failed:
                next_action = "Scoring failed: review this resume by hand or run it again."
            elif res.score.suspicious:
                next_action = "This resume has hidden text or text aimed at the reviewer. Don't rely on the score."
                follow_up_note = "; ".join(f for f in res.score.flags if f.startswith(("text-for", "hidden-text")))
            elif res.outreach.decision == "review":
                missing = missing_skills(criteria.must_have_skills, res.score.skill_matches)
                next_action = f"Score {res.score.total_score} is near the cutoff: read this resume and decide."
                follow_up_note = f"Must-haves not found: {', '.join(missing) or 'none'}."
            else:
                stage_guess = "shortlisted" if res.outreach.decision == "invite" else "rejected"
                try:
                    guidance = crew.tracker_guidance(res.score, stage_guess)
                    next_action, follow_up_note = guidance.next_action, guidance.follow_up_note
                except Exception as e:  # noqa: BLE001 — the note is optional; keep the results
                    warnings.append(f"tracker-guidance-failed: {type(e).__name__}")
            apply_screening(
                store, role, res, invite_threshold,
                next_action=next_action, follow_up_note=follow_up_note,
                review_threshold=review_threshold,
            )

    _emit(progress, "Done", 1.0)
    failed = sum(s.scoring_failed for s in scores)
    manifest = {
        "role": role,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": round(time.time() - started, 2),
        "models": {"reasoning": REASONING_MODEL, "fast": FAST_MODEL, "embedding": EMBEDDING_MODEL},
        "counts": {
            "total": len(resumes), "shortlisted": len(shortlist),
            "screened_out": len(screened_out), "top_k": min(top_k, len(scores)),
            "failed": failed,
        },
        "decisions": {d: sum(r.outreach.decision == d for r in results) for d in ("invite", "review", "reject")},
        "warnings": warnings,
    }
    return PipelineResult(role=role, criteria=criteria, results=results, screened_out=screened_out, manifest=manifest)


def parse_inputs(jd_path: str | Path, resume_paths: list[str | Path]) -> tuple[str, list[ParsedDocument]]:
    """Convenience for the CLI: parse a JD file + resume files into pipeline inputs.

    The JD is parsed strictly (an unreadable JD aborts the run); resumes go through
    ``safe_parse_document`` so a single corrupt file is flagged, not fatal.
    """
    jd_text = parse_document(jd_path).text
    resumes = [safe_parse_document(p) for p in resume_paths]
    return jd_text, resumes
