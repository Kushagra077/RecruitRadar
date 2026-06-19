"""End-to-end orchestration: parse -> pre-filter -> score -> generate -> track -> export.

The score is assembled deterministically here:
  * the must/nice skill criteria are recomputed from the *evidence-validated* matches
    (so a fabricated skill the guard drops directly lowers the score),
  * experience/culture keep the LLM's judgment,
  * the total is the weighted sum from `scoring.aggregate`.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from pydantic import BaseModel

from . import crew
from .config import (
    DEFAULT_WEIGHTS,
    EMBEDDING_MODEL,
    FAST_MODEL,
    INVITE_THRESHOLD,
    MAX_CONCURRENCY,
    REASONING_MODEL,
    SHORTLIST_M,
    TOP_K,
)
from .embeddings import prefilter
from .guards import validate_evidence
from .models import (
    CandidateScore,
    DraftCriterion,
    JobCriteria,
    ResumeScoreDraft,
    ScreeningResult,
)
from .observability import init_observability, traceable
from .parsing import ParsedDocument, parse_document
from .scoring import aggregate
from .tracker.stages import apply_screening
from .tracker.store import TrackerStore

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


def _skill_fraction(job_skills: list[str], matches) -> float:
    """Fraction of JD skills with *validated* evidence (case/substring tolerant)."""
    if not job_skills:
        return 0.0
    found = [m.skill.lower() for m in matches if m.status == "found"]
    hits = 0
    for s in job_skills:
        sl = s.lower()
        if any(sl == f or sl in f or f in sl for f in found):
            hits += 1
    return hits / len(job_skills)


def build_candidate_score(
    criteria: JobCriteria,
    draft: ResumeScoreDraft,
    parsed: ParsedDocument,
    weights: dict[str, float],
) -> CandidateScore:
    """Apply the hallucination guard, recompute skill criteria, aggregate the total."""
    validated, guard_flags = validate_evidence(draft.skill_matches, parsed.text)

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


def _concurrent(fn, items: list, max_workers: int, progress: Progress | None, label: str) -> list:
    out: list = [None] * len(items)
    if not items:
        return out
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(fn, item): i for i, item in enumerate(items)}
        done = 0
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
            done += 1
            _emit(progress, label, done / len(items))
    return out


def _merge_usage(usages: list[dict]) -> dict:
    merged: dict[str, float] = {}
    for u in usages:
        for k, v in (u or {}).items():
            if isinstance(v, (int, float)):
                merged[k] = merged.get(k, 0) + v
    merged["llm_calls"] = len([u for u in usages if u])
    return merged


@traceable(name="recruitradar.screening", run_type="chain")
def run_screening(
    jd_text: str,
    resumes: list[ParsedDocument],
    *,
    role: str | None = None,
    top_k: int = TOP_K,
    shortlist_m: int = SHORTLIST_M,
    invite_threshold: int = INVITE_THRESHOLD,
    weights: dict[str, float] | None = None,
    store: TrackerStore | None = None,
    progress: Progress | None = None,
) -> PipelineResult:
    init_observability()
    started = time.time()
    usages: list[dict] = []

    # 1) JD analysis ------------------------------------------------------
    _emit(progress, "Analyzing job description", 0.05)
    criteria, u = crew.analyze_jd(jd_text)
    usages.append(u)
    role = role or criteria.title
    weights = weights or criteria.weights or DEFAULT_WEIGHTS

    # 2) Embedding pre-filter --------------------------------------------
    _emit(progress, "Pre-filtering resumes", 0.15)
    by_file = {r.source_file: r for r in resumes}
    ranked = prefilter(jd_text, [(r.source_file, r.text) for r in resumes], top_m=shortlist_m, model=EMBEDDING_MODEL)
    shortlist = [by_file[k] for k, _ in ranked]
    shortlist_files = {r.source_file for r in shortlist}
    screened_out = [r.guessed_name for r in resumes if r.source_file not in shortlist_files]

    # 3) Score the shortlist (concurrent) --------------------------------
    _emit(progress, "Scoring resumes", 0.2)

    def _score(parsed: ParsedDocument):
        draft, u = crew.score_resume(criteria, parsed)
        return build_candidate_score(criteria, draft, parsed, weights), u

    scored = _concurrent(_score, shortlist, MAX_CONCURRENCY, progress, "Scoring resumes")
    scores = [s for s, _ in scored]
    usages.extend(u for _, u in scored)
    scores.sort(key=lambda s: s.total_score, reverse=True)

    # 4) Generate interview kits (top-K) + outreach (all) ----------------
    _emit(progress, "Generating interview kits & outreach", 0.6)
    top_k_files = {s.source_file for s in scores[:top_k]}

    def _generate(score: CandidateScore):
        decision = "invite" if score.total_score >= invite_threshold else "reject"
        outreach, u1 = crew.draft_outreach(criteria, score, decision)
        kit, u2 = (crew.design_interview(criteria, score) if score.source_file in top_k_files else (None, {}))
        return ScreeningResult(score=score, interview_kit=kit, outreach=outreach), [u1, u2]

    generated = _concurrent(_generate, scores, MAX_CONCURRENCY, progress, "Generating")
    results = [r for r, _ in generated]
    for _, us in generated:
        usages.extend(us)

    # 5) Tracker: guidance + persist (sequential; writes to SQLite) ------
    _emit(progress, "Updating candidate tracker", 0.9)
    if store is not None:
        for res in results:
            stage_guess = "shortlisted" if res.outreach.decision == "invite" else "rejected"
            guidance, u = crew.tracker_guidance(res.score, stage_guess)
            usages.append(u)
            apply_screening(
                store, role, res, invite_threshold,
                next_action=guidance.next_action, follow_up_note=guidance.follow_up_note,
            )

    _emit(progress, "Done", 1.0)
    manifest = {
        "role": role,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": round(time.time() - started, 2),
        "models": {"reasoning": REASONING_MODEL, "fast": FAST_MODEL, "embedding": EMBEDDING_MODEL},
        "counts": {"total": len(resumes), "shortlisted": len(shortlist), "screened_out": len(screened_out), "top_k": min(top_k, len(scores))},
        "usage": _merge_usage(usages),
    }
    return PipelineResult(role=role, criteria=criteria, results=results, screened_out=screened_out, manifest=manifest)


def parse_inputs(jd_path: str | Path, resume_paths: list[str | Path]) -> tuple[str, list[ParsedDocument]]:
    """Convenience for the CLI: parse a JD file + resume files into pipeline inputs."""
    jd_text = parse_document(jd_path).text
    resumes = [parse_document(p) for p in resume_paths]
    return jd_text, resumes
