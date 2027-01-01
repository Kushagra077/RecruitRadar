"""Saved model replies, graded with today's code. No model and no network.

If a change to guards.py, scoring.py or pipeline.py makes these numbers worse, the build
fails. A new prompt or model needs new replies: see evals/run.py.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from evals.build import EVALS, JOBS, resume_file, sources
from evals.grade import decisions, labels, ordered_pairs, skill_counts
from evals.run import criteria_for, parsed_resume, read, results_file
from evals.trace import trace
from recruitradar import config
from recruitradar.guards import validate_evidence
from recruitradar.models import SkillMatch

MODEL = "gemini-3.5-flash-lite.v2"


@pytest.fixture(scope="module")
def rows():
    return [r for r in read(results_file("skills", MODEL)) if "draft" in r]


def test_every_resume_has_a_complete_label():
    gold = labels()
    for job in JOBS:
        c = criteria_for(job)
        assert sorted(gold[job, r]["rank"] for r in sources(job)) == list(range(1, 9))
        for resume, source in sources(job).items():
            assert resume_file(job, source).exists()
            assert set(gold[job, resume]["skills"]) == {*c.must_have_skills, *c.nice_to_have_skills}


def test_skill_matching_has_not_got_worse(rows):
    # Measured: 132 right, 2 false finds, 4 missed. One spare each, as OCR differs between machines.
    c = skill_counts(rows)
    assert len(rows) == 24
    assert c["fp"] <= 3 and c["fn"] <= 5, c["wrong"]


def test_decisions_and_order_have_not_got_worse(rows):
    d = decisions(rows, config.INVITE_THRESHOLD, config.REVIEW_THRESHOLD)
    assert not d["wrongly rejected"] and not d["wrongly invited"], dict(d)
    assert len(d["review"]) <= 11, d["review"]  # measured: 10; more would mean deciding less
    good, total = ordered_pairs(rows)
    assert total == 84 and good >= 70


def test_every_labelled_skill_has_a_line_that_proves_it():
    gold, lines = labels(), read(EVALS / "labels" / "evidence.claude.jsonl")
    assert {(e["job"], e["resume"], e["skill"]) for e in lines} == {
        (*who, skill) for who, row in gold.items() for skill, has in row["skills"].items() if has
    }
    for e in lines:
        source = " ".join(sources(e["job"])[e["resume"]].read_text(encoding="utf-8").split())
        assert e["evidence"] in source, e


@pytest.mark.parametrize(("model", "fewest"), [(MODEL, 131), ("qwen3.5-4b.v2", 116)])
def test_skills_are_not_lost_at_an_earlier_step(model, fewest):
    steps = Counter(x["step"] for x in trace(read(results_file("skills", model))))
    assert sum(steps.values()) == 136 and steps["ok"] >= fewest, steps
    # A parsing change shows up as "not read", a guard change as "quote rejected".
    assert steps["not read"] == 0 and steps["quote rejected"] <= 1, steps


def test_the_trace_names_the_step_that_failed():
    row = next(r for r in read(results_file("skills", MODEL)) if r["resume"] == "amara_okafor")

    def step(change):
        broken = json.loads(json.dumps(row))
        change(broken)
        return next(x["step"] for x in trace([broken]) if x["skill"] == "Docker")

    def docker(r):
        return next(m for m in r["draft"]["skill_matches"] if m["skill"] == "Docker")

    assert step(lambda r: None) == "ok"
    assert step(lambda r: r.pop("draft")) == "no valid reply"
    assert step(lambda r: r["draft"]["skill_matches"].remove(docker(r))) == "no verdict"
    assert step(lambda r: docker(r).update(status="not_found")) == "said not found"
    assert step(lambda r: docker(r).update(evidence_quote="Ran the container guild at NASA")) == "quote rejected"


def test_the_guard_catches_every_invented_quote():
    """Claims for skills each resume lacks, backed by a made-up sentence."""
    gold, caught, total = labels(), 0, 0
    for job in JOBS:
        docs = {r: parsed_resume(job, r).text for r in sources(job)}
        for resume, text in docs.items():
            for skill, has in gold[job, resume]["skills"].items():
                if not has:
                    quote = f"Led a team of nine using {skill} across four regions for six years"
                    result, _ = validate_evidence([SkillMatch(skill=skill, status="found", evidence_quote=quote)], text)
                    total += 1
                    caught += result[0].status == "not_found"
    assert total == 80 and caught == total
