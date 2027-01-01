"""Output artifacts: ranked CSV, per-candidate draft files, run manifest."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import ScreeningResult
from .pipeline import PipelineResult, missing_skills


def results_table(result: PipelineResult) -> list[dict]:
    """Flat rows for the ranked CSV / the Streamlit dataframe."""
    rows = []
    for i, res in enumerate(result.results, 1):
        s = res.score
        must_haves = result.criteria.must_have_skills
        missing = [] if s.scoring_failed else missing_skills(must_haves, s.skill_matches)
        rows.append(
            {
                "rank": i,
                "candidate": s.candidate_name,
                "score": s.total_score,
                "decision": res.outreach.decision,
                "source_file": s.source_file,
                "missing_must_haves": "; ".join(missing),
                "flags": "; ".join(s.flags),
            }
        )
    return rows


def draft_markdown(res: ScreeningResult) -> str:
    """Human-readable per-candidate file: score breakdown + interview kit + email."""
    s = res.score
    lines = [
        f"# {s.candidate_name} — {s.total_score}/100 ({res.outreach.decision.upper()})",
        "",
        f"_Source: {s.source_file}_",
        "",
        f"**Summary:** {s.summary}",
        "",
        "## Score breakdown (why this score)",
        "",
        "| Criterion | Weight | Raw | Points | Reasoning |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in s.criteria:
        lines.append(
            f"| {c.name} | {c.weight:.2f} | {c.raw_score:.2f} | {c.contribution:.1f} | {c.reasoning} |"
        )
    if s.flags:
        lines += ["", "**Flags:** " + ", ".join(s.flags)]

    lines += ["", "## Evidence"]
    for m in s.skill_matches:
        if m.status == "found":
            lines.append(f"- ✅ **{m.skill}** — \"{m.evidence_quote}\"")
        else:
            lines.append(f"- ❌ **{m.skill}** — not found")

    if res.interview_kit:
        lines += ["", "## Interview kit", "", "### Technical"]
        for q in res.interview_kit.technical_questions:
            lines += [f"- **{q.text}**", f"  - Look for: {q.rationale}", f"  - Probes: {q.tied_to}"]
        lines += ["", "### Behavioral"]
        for q in res.interview_kit.behavioral_questions:
            lines += [f"- **{q.text}**", f"  - Look for: {q.rationale}", f"  - Probes: {q.tied_to}"]

    if s.scoring_failed:
        lines += ["", "No email was drafted: scoring failed, so a person needs to review this resume."]
        return "\n".join(lines)
    if res.outreach.decision == "review":
        why = "the resume has suspicious text (see Flags)" if s.suspicious else "the score is near the cutoff"
        lines += ["", f"No email was drafted: {why}, so a person needs to decide."]
        return "\n".join(lines)

    lines += [
        "",
        f"## Outreach email ({res.outreach.decision})",
        "",
        f"**Subject:** {res.outreach.subject}",
        "",
        res.outreach.body,
    ]
    if res.outreach.personalization_notes:
        lines += ["", "_Personalization:_ " + "; ".join(res.outreach.personalization_notes)]
    return "\n".join(lines)


def _slug(name: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "candidate"


def export_results(result: PipelineResult, out_dir: str | Path) -> dict[str, Path]:
    """Write ranked.csv, drafts/<candidate>.md, and manifest.json. Returns the paths."""
    out_dir = Path(out_dir)
    drafts_dir = out_dir / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "ranked.csv"
    rows = results_table(result)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["rank"])
        writer.writeheader()
        writer.writerows(rows)

    for res in result.results:
        (drafts_dir / f"{_slug(res.score.candidate_name)}.md").write_text(
            draft_markdown(res), encoding="utf-8"
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(result.manifest, indent=2), encoding="utf-8")

    return {"csv": csv_path, "drafts": drafts_dir, "manifest": manifest_path}
