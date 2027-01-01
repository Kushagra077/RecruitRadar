"""Render evals/<job>/source/*.txt to the PDF, DOCX and scanned files the pipeline reads.

Run:  uv run python -m evals.build
"""

from __future__ import annotations

from pathlib import Path

from scripts.generate_fixtures import text_to_docx, text_to_pdf, text_to_scanned_pdf

EVALS = Path(__file__).resolve().parent
JOBS = {"backend": "dev", "analyst": "test", "marketing": "test"}
RENDER = {".pdf": text_to_pdf, ".docx": text_to_docx, ".scan": text_to_scanned_pdf}


def sources(job: str) -> dict[str, Path]:
    """Resume id -> its source text, e.g. "hugo_marchetti" -> .../hugo_marchetti.scan.txt."""
    return {p.name.split(".")[0]: p for p in sorted((EVALS / job / "source").glob("*.txt"))}


def resume_file(job: str, source: Path) -> Path:
    name, kind = source.stem.split(".")
    return EVALS / job / "resumes" / (f"{name}_scan.pdf" if kind == "scan" else f"{name}.{kind}")


def main() -> None:
    for job in JOBS:
        (EVALS / job / "resumes").mkdir(exist_ok=True)
        for source in sources(job).values():
            out = resume_file(job, source)
            RENDER["." + source.stem.split(".")[1]](out, source.read_text(encoding="utf-8"))
            print(f"  wrote {out.relative_to(EVALS.parent)}")


if __name__ == "__main__":
    main()
