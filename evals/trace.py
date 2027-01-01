"""Where does a skill get lost: reading, answering, understanding or checking?

Run:  uv run python -m evals.trace gemini-3.5-flash-lite.v2 qwen3.5-4b.v2 [--lost]

Each skill a person has is followed from the resume to the score, using the line that proves
it (labels/evidence.claude.jsonl). It stops at the first step that fails:

  1. read        the line is in the text the model was given        (OCR or parsing problem)
  2. answered    the model gave a valid reply with a verdict on it  (task completion problem)
  3. understood  the model said "found"                             (understanding problem)
  4. kept        the quote passed the evidence guard                (quoting problem)
"""

from __future__ import annotations

import argparse
from collections import Counter

from recruitradar.config import EVIDENCE_FUZZ_THRESHOLD
from recruitradar.guards import _quote_supported
from recruitradar.models import SkillMatch

from .build import EVALS
from .grade import found, labels, ratio, rescore
from .run import parsed_resume, read, results_file

STEPS = ("not read", "no valid reply", "no verdict", "said not found", "quote rejected", "ok")
HOW = ("same words", "other name", "described", "only listed")


def trace(rows: list[dict]) -> list[dict]:
    """One line per skill that a person has, with the step where it was lost, or "ok"."""
    replies = {(r["job"], r["resume"]): r for r in rows}
    out = []
    for e in read(EVALS / "labels" / "evidence.claude.jsonl"):
        job, resume, skill = e["job"], e["resume"], e["skill"]
        row = replies.get((job, resume))
        if row is None:
            continue
        if not _quote_supported(e["evidence"], parsed_resume(job, resume).text, EVIDENCE_FUZZ_THRESHOLD):
            step = "not read"
        elif "draft" not in row:
            step = "no valid reply"
        else:
            matches = [SkillMatch(**m) for m in row["draft"]["skill_matches"]]
            # Pretend every verdict was "found": a skill still missing was never answered.
            claimed = [m.model_copy(update={"status": "found"}) for m in matches]
            if not found(job, claimed)[skill]:
                step = "no verdict"
            elif not found(job, matches)[skill]:
                step = "said not found"
            else:
                step = "ok" if found(job, rescore(row).skill_matches)[skill] else "quote rejected"
        out.append({**e, "step": step})
    return out


def report(model: str, show_lost: bool) -> None:
    rows = read(results_file("skills", model))
    lines = trace(rows)
    steps = Counter(x["step"] for x in lines)
    was_read = [x for x in lines if x["step"] != "not read"]
    answered = [x for x in was_read if x["step"] not in ("no valid reply", "no verdict")]
    understood = [x for x in answered if x["step"] != "said not found"]
    print(f"\n## {model}: {len(lines)} skills that people have, in {len(rows)} resumes")
    print(f"  reading recall          {ratio(len(was_read), len(lines))}")
    print(f"  task completion         {ratio(sum('draft' in r for r in rows), len(rows))} resumes with a valid reply, "
          f"{ratio(len(answered), len(was_read))} skills with a verdict")
    print(f"  understanding recall    {ratio(len(understood), len(answered))}")
    print("    by how it is written: " + ", ".join(
        f"{how} {ratio(sum(x['how'] == how for x in understood), sum(x['how'] == how for x in answered))}" for how in HOW))
    print(f"  kept by the guard       {ratio(steps['ok'], len(understood))}")
    print(f"  end to end              {ratio(steps['ok'], len(lines))}   lost at: "
          + (", ".join(f"{s} {steps[s]}" for s in STEPS[:-1] if steps[s]) or "nothing"))
    if show_lost:
        for x in lines:
            if x["step"] != "ok":
                print(f"    {x['step']:15} {x['how']:11} {x['resume']:17} {x['skill'][:34]:34} <- {x['evidence']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--lost", action="store_true", help="list every lost skill with the line that proves it")
    args = parser.parse_args()
    assert labels()
    for model in args.models:
        report(model, args.lost)


if __name__ == "__main__":
    main()
