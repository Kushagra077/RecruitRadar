"""A page for labelling the eval resumes by hand. It never calls a model.

Run:  uv run streamlit run evals/label.py
Saves evals/labels/<your name>.jsonl after every resume, so you can stop at any time.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import streamlit as st

EVALS = Path(__file__).resolve().parent
sys.path.insert(0, str(EVALS.parent))

from evals.build import JOBS, sources

LABELS = EVALS / "labels"


def load(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {(r["job"], r["resume"]): r for r in rows}


def save(path: Path, rows: dict[tuple[str, str], dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    text = "".join(json.dumps(rows[key], ensure_ascii=False) + "\n" for key in sorted(rows))
    path.write_text(text, encoding="utf-8")


def yes_no(label: str, saved: bool | None, key: str) -> bool | None:
    index = None if saved is None else int(not saved)
    answer = st.radio(label, ["Yes", "No"], index=index, horizontal=True, key=key)
    return None if answer is None else answer == "Yes"


def main() -> None:
    st.set_page_config(page_title="Label the eval set", layout="wide")
    with st.sidebar:
        name = re.sub(r"\W+", "_", st.text_input("Your name").strip().lower())
        job = st.selectbox("Job", list(JOBS))
        st.markdown((EVALS / "RULES.md").read_text(encoding="utf-8"))
    if not name:
        st.info("Read the rules on the left, then enter your name to start.")
        return

    path = LABELS / f"{name}.jsonl"
    rows = load(path)
    resumes = sources(job)
    criteria = json.loads((EVALS / job / "criteria.json").read_text(encoding="utf-8"))
    done = [r for r in resumes if (job, r) in rows]
    st.progress(len(done) / len(resumes), text=f"{criteria['title']}: {len(done)} of {len(resumes)} labelled")

    resume = st.selectbox(
        "Resume", list(resumes), key=f"{job}-resume",
        format_func=lambda r: ("✓ " if r in done else "") + r.replace("_", " ").title(),
    )
    row = rows.get((job, resume), {})
    left, right = st.columns([3, 2])
    left.code(resumes[resume].read_text(encoding="utf-8"), language=None, wrap_lines=True)
    with right, st.form(f"{name}-{job}-{resume}"):
        skills = {}
        for heading, key in (("Must-have", "must_have_skills"), ("Nice-to-have", "nice_to_have_skills")):
            st.subheader(heading)
            for skill in criteria[key]:
                saved = row.get("skills", {}).get(skill)
                skills[skill] = yes_no(skill, saved, f"{name}-{job}-{resume}-{skill}")
        st.subheader("Decision")
        interview = yes_no(
            f"Interview? (asks for {criteria['min_years_experience']}+ years)",
            row.get("interview"), f"{name}-{job}-{resume}-interview",
        )
        note = st.text_input("Note", row.get("note", ""), key=f"{name}-{job}-{resume}-note")
        if st.form_submit_button("Save", type="primary"):
            if interview is None or None in skills.values():
                st.error("Answer every question first.")
            else:
                rows[job, resume] = {
                    "job": job, "resume": resume, "labeller": name, "skills": skills,
                    "interview": interview, "note": note, "rank": row.get("rank"),
                }
                save(path, rows)
                st.rerun()

    if len(done) == len(resumes):
        with st.form(f"{name}-{job}-order"):
            st.subheader("Order: who would you call first?")
            ranks = {
                r: st.number_input(
                    r.replace("_", " ").title(), 1, len(resumes), rows[job, r]["rank"], key=f"{name}-{job}-{r}-rank"
                )
                for r in resumes
            }
            if st.form_submit_button("Save order", type="primary"):
                if sorted(x or 0 for x in ranks.values()) != list(range(1, len(resumes) + 1)):
                    st.error(f"Use each number from 1 to {len(resumes)} once.")
                else:
                    for r, rank in ranks.items():
                        rows[job, r]["rank"] = rank
                    save(path, rows)
                    st.success("Saved. This job is finished.")


main()
