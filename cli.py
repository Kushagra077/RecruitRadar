"""RecruitRadar batch CLI.

    uv run python cli.py --jd data/sample_jd.md --resumes data/resumes/ \
        --out outputs/ --shortlist-m 25 --top-k 5
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from recruitradar import config, pipeline
from recruitradar.export import export_results
from recruitradar.tracker.store import TrackerStore

RESUME_EXTS = {".pdf", ".docx", ".txt"}


def _collect_resumes(spec: str) -> list[Path]:
    p = Path(spec)
    if p.is_dir():
        return [f for f in sorted(p.iterdir()) if f.suffix.lower() in RESUME_EXTS]
    return [Path(f) for f in sorted(glob.glob(spec)) if Path(f).suffix.lower() in RESUME_EXTS]


def main() -> int:
    ap = argparse.ArgumentParser(description="RecruitRadar — batch resume screening")
    ap.add_argument("--jd", required=True, help="path to the job description (pdf/docx/txt/md)")
    ap.add_argument("--resumes", required=True, help="folder or glob of resume files")
    ap.add_argument("--out", default=str(config.OUTPUTS_DIR), help="output directory")
    ap.add_argument("--shortlist-m", type=int, default=config.SHORTLIST_M)
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    ap.add_argument("--invite-threshold", type=int, default=config.INVITE_THRESHOLD)
    ap.add_argument(
        "--review-threshold", type=int, default=config.REVIEW_THRESHOLD,
        help="from this score up to the invite threshold, a person decides",
    )
    args = ap.parse_args()

    if missing := config.missing_keys():
        print(f"ERROR: set {' and '.join(missing)} (see .env.example).", file=sys.stderr)
        return 1

    resume_paths = _collect_resumes(args.resumes)
    if not resume_paths:
        print(f"ERROR: no resumes found at {args.resumes}", file=sys.stderr)
        return 1
    if len(resume_paths) > config.MAX_RESUME_FILES:
        print(
            f"ERROR: {len(resume_paths)} resumes exceeds the limit of {config.MAX_RESUME_FILES}.",
            file=sys.stderr,
        )
        return 1
    max_bytes = config.MAX_FILE_MB * 1024 * 1024
    oversized = [p.name for p in resume_paths if p.stat().st_size > max_bytes]
    if oversized:
        print(
            f"ERROR: file(s) over {config.MAX_FILE_MB}MB: {', '.join(oversized)}",
            file=sys.stderr,
        )
        return 1

    print(f"Parsing JD + {len(resume_paths)} resumes…")
    jd_text, resumes = pipeline.parse_inputs(args.jd, resume_paths)
    if not jd_text.strip():
        print(f"ERROR: the job description at {args.jd} is empty or unreadable.", file=sys.stderr)
        return 1

    def progress(label: str, frac: float) -> None:
        print(f"  [{int(frac * 100):3d}%] {label}")

    result = pipeline.run_screening(
        jd_text, resumes,
        top_k=args.top_k, shortlist_m=args.shortlist_m,
        invite_threshold=args.invite_threshold, review_threshold=args.review_threshold,
        store=TrackerStore(config.DB_PATH), progress=progress,
    )

    paths = export_results(result, args.out)
    print(f"\nRole: {result.role}  ({result.manifest['elapsed_seconds']}s)\n")
    print(f"{'#':>2}  {'score':>5}  {'decision':<8}  candidate")
    for i, res in enumerate(result.results, 1):
        print(f"{i:>2}  {res.score.total_score:>5}  {res.outreach.decision:<8}  {res.score.candidate_name}")
    print(f"\nWrote: {paths['csv']}  |  {paths['drafts']}/  |  {paths['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
