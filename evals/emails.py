"""Draft emails from saved scores, to be read by hand.

Run:  uv run python -m evals.emails gemini-3.5-flash-lite.v2 dev
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from recruitradar import config, crew

from .build import EVALS, JOBS
from .grade import rescore
from .run import criteria_for, parsed_resume, read, results_file

# A blank the model left for someone to fill in, such as [Company Name].
PLACEHOLDER = re.compile(r"\[[A-Za-z][^\]]{2,60}\]")


def main() -> None:
    scored, split = sys.argv[1:3]
    rows = [r for r in read(results_file("skills", scored)) if "draft" in r and JOBS[r["job"]] == split]

    def write(row: dict) -> dict:
        score = rescore(row)
        # Saved in January 2027 with one cutoff at 70. Near the cutoff the app now drafts no email.
        decision = "invite" if score.total_score >= 70 else "reject"
        email = crew.draft_outreach(criteria_for(row["job"]), score, decision)
        text = f"{email.subject}\n{email.body}"
        resume = parsed_resume(row["job"], row["resume"]).text
        return {
            "job": row["job"], "resume": row["resume"], "score": score.total_score, "decision": decision,
            "model_decision": email.decision, "subject": email.subject, "body": email.body,
            "placeholders": PLACEHOLDER.findall(text),
            # Numbers are the easiest made-up facts to spot. "30 minutes" is not one, so read them.
            "numbers_not_in_resume": sorted(set(re.findall(r"\d[\d,.]*\d|\d", text)) - set(re.findall(r"\d[\d,.]*\d|\d", resume))),
        }

    with ThreadPoolExecutor(2) as pool:
        out = list(pool.map(write, rows))
    path = EVALS / "results" / f"emails.{config.FAST_MODEL.split('/')[-1]}.{split}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"{len(out)} emails in {path.relative_to(EVALS.parent)}")


if __name__ == "__main__":
    main()
