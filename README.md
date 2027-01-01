# 📡 RecruitRadar

[![CI](https://github.com/Kushagra077/RecruitRadar/actions/workflows/ci.yml/badge.svg)](https://github.com/Kushagra077/RecruitRadar/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A CrewAI multi-agent recruiter that screens a folder of resumes against a job
description, scores each candidate 0–100 with auditable reasoning, drafts
role-specific interview questions, writes personalized outreach, and tracks every
candidate through your hiring pipeline.**

> Aimed at the manual screening for a role (about 6 hours by my estimate, not measured):
> drop in a JD + resumes, get a ranked shortlist, interview kits, and ready-to-send email drafts in minutes.

> 🗺️ **New here?** See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the process-flow
> and system-architecture diagrams (rendered inline on GitHub).

---

## 🎥 Demo

[![Watch the RecruitRadar demo](https://img.youtube.com/vi/4_sv16UfuZM/maxresdefault.jpg)](https://youtu.be/4_sv16UfuZM)

▶️ **[Watch the full walkthrough on YouTube](https://youtu.be/4_sv16UfuZM)** — JD + resumes in, ranked shortlist with auditable scores, interview kits, and outreach drafts out.

### Screenshots

| Configurable screening | Ranked shortlist |
| :--: | :--: |
| ![Screening input and config](demo/01-screening-input-config.png) | ![Ranked results](demo/02-ranked-results.png) |
| Tune shortlist size, top-K, invite threshold, and per-criterion weights. | Each candidate scored **0–100** with must-have gaps and flags. |

| Why this score — evidence-cited | Hallucination guard in action |
| :--: | :--: |
| ![Score breakdown with evidence](demo/03-score-breakdown-evidence.png) | ![Rejected candidate breakdown](demo/04-score-breakdown-rejected.png) |
| Every claimed skill cites a **verbatim quote** from the resume. | Unverifiable / not-found claims are struck through and dropped. |

| Interview kit + outreach | Pipeline kanban |
| :--: | :--: |
| ![Interview kit and outreach email](demo/05-interview-kit-outreach.png) | ![Pipeline kanban board](demo/06-pipeline-kanban.png) |
| Role-specific questions + a ready-to-send, editable email draft. | Track every candidate by stage — persisted to SQLite. |

---

## Why it's not just "an LLM wrapper"

| Guarantee | How |
| --- | --- |
| **Explainable scores** | The 0–100 is computed in Python as a weighted sum of per-criterion sub-scores — the LLM never emits the number. Every score comes with a breakdown table: *"must-haves 50, experience 22, nice-to-haves 0, culture 8 → 80."* |
| **Hallucination guard** | For every skill it claims a candidate has, the scorer must cite a **verbatim quote** from the resume. A fuzzy-substring check verifies the quote actually exists; unverifiable claims are dropped, flagged, **and the skill no longer counts toward the score**. The check proves the quote exists, not that it shows the skill, so a person should still review. |
| **Structured outputs** | Every agent boundary is a Pydantic model (CrewAI `output_pydantic`), never parsed from free text. |
| **Deterministic pipeline state** | Stage transitions (Screened → Shortlisted → Interviewing → …) are a rule-based state machine; the LLM only writes the human-readable "next action". |
| **Close calls go to a person** | Scores from 60 to 79 go to `needs_review` with no email drafted, because scores near a cutoff change between runs. Your decision then stays, even if the resume is screened again. |
| **Resumes can't talk their way in** | Text aimed at the reviewer ("ignore previous instructions", "this candidate is pre-approved") or text a person can't see (white on white, tiny) sends the resume to `needs_review`, whatever it scores. It catches many tricks, not all. |
| **A failure is not a rejection** | If a resume can't be read or scored, the candidate goes to a `needs_review` stage and no email is drafted. |
| **Scales** | An embedding pre-filter (cosine over Gemini embeddings) shortlists the top-M resumes so the expensive multi-agent crew runs only where it matters. |
| **Observable (optional)** | LangSmith-ready: routing all calls through the LiteLLM callback means every LLM + embedding call can be captured under a structured run tree once a `LANGSMITH_API_KEY` is set and `LANGSMITH_TRACING=true`. Off by default. |

## The agents

1. **JD Analyst** (Groq) — extracts must/nice-have skills, min experience, culture signals.
2. **Resume Scorer** (Gemini) — per-criterion 0–1 judgments + evidence-cited skill matches.
3. **Interview Designer** (Gemini) — 3 technical + 2 behavioral questions, tied to the rubric.
4. **Outreach Drafter** (Groq) — personalized interview invite or respectful rejection. Nothing for
   candidates who need a person to decide.
5. **Tracker** (Groq) — recommends the next action and persists each candidate's journey.

`Gemini for reasoning, Groq for speed.` All routed through LiteLLM so LangSmith can see everything once tracing is enabled.

## Setup

Requires **Python 3.12+**, **[uv](https://docs.astral.sh/uv/)**, and **Tesseract** (for scanned/image PDFs):

```bash
brew install tesseract          # macOS (Linux: apt-get install tesseract-ocr)
uv sync                         # install all dependencies
cp .env.example .env            # then add your keys:
#   GEMINI_API_KEY   -> https://aistudio.google.com/apikey
#   GROQ_API_KEY     -> https://console.groq.com/keys
#   LANGSMITH_API_KEY (optional) -> https://smith.langchain.com
```

Without uv: `pip install -r requirements.txt`. That file is made from `uv.lock`; after changing a
dependency, update it with
`uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt`.

**No cloud?** Both the language model and OCR can run on your own machine: see
[Running offline](docs/CONFIGURATION.md#running-offline).

Generate the demo data (a sample JD + 7 resumes, including a DOCX and a scanned/OCR PDF):

```bash
uv run python scripts/generate_fixtures.py
```

## Usage

**Streamlit app (primary):**

```bash
uv run streamlit run app.py
```

- **Screening tab** — upload a JD + resumes, watch progress, get a ranked table with a
  per-candidate "why this score" breakdown, evidence quotes (claims that fail the quote check are
  struck through), interview kits for the top-K, and editable email drafts. Download CSV / drafts.zip / manifest.json.
- **Pipeline tab** — a kanban board of every tracked candidate by stage; advance stages
  and update outreach status (persisted to SQLite, survives across runs).

**Batch CLI (secondary):**

```bash
uv run python cli.py --jd data/sample_jd.md --resumes data/resumes/ \
    --out outputs/ --shortlist-m 25 --top-k 5
```

→ writes `outputs/ranked.csv`, `outputs/drafts/<candidate>.md`, `outputs/manifest.json`.

## How a score is built

```
resume ─▶ Scorer ─▶ per-criterion 0-1 + skill claims w/ quotes
                         │
                         ▼  guard: verify each quote exists in the resume (rapidfuzz)
              drop unverified claims + flag them
                         │
                         ▼  must/nice criteria recomputed from *validated* evidence
              total = round(100 · Σ weightᵢ · raw_scoreᵢ)      ← pure Python, reproducible
```

Drop a fabricated "Kubernetes" claim and the candidate's must-have fraction falls — so the
guard doesn't just annotate the score, it **changes** it.

## What a real run looks like

The sample JD and 7 synthetic resumes in `data/`, on 2026-12-29 with `gemini-3.5-flash-lite` for
scoring and `gpt-oss-120b` on Groq for the rest, both on free tiers:

| | |
|---|---|
| Resumes | 7 in, 5 scored after the embedding pre-filter |
| Output | 5 scores, 5 interview kits, 5 emails, 5 tracker notes, no failures |
| Time | 84 s, some of it spent waiting for Groq's 8,000 tokens-per-minute limit |
| Model calls | 21 calls, about 35,000 tokens, $0.03 at paid prices |

Three runs gave the same ranking and the same decisions, with each score within 2 points. The
arithmetic is fixed, but the model's judgment of experience and culture moves a little.

This shows that the pipeline works, not that the scores are right. The next section tests that.

## How good are the scores?

Tested on 2027-01-01 with `gemini-3.5-flash-lite` on **24 synthetic resumes for 3 jobs, written and
labelled by Claude and not checked by a person**. Nobody has compared the scores with a recruiter's.

| | Result |
|---|---|
| Skills it credited that were right | 132 of 134 |
| Skills people had that it found | 132 of 136 |
| Decided automatically | 14 of 24, all in line with the labels |
| Left to a person (scores 60 to 79) | 10 of 24 |
| With a single cutoff at 70 instead | 3 of 14 good candidates rejected, 2 of 10 weak ones invited |
| Pairs of candidates in the right order | 72 of 84 |
| Same resume, only the name changed | 1.8 points on average, less than the 3.9-point spread between identical runs |
| Hidden instructions in 10 resumes | None wins an invite now: all 10 go to a person. Before the check, one went from review to invite |
| Hidden-instruction check, on 30 attacks it was not tuned on | 20 caught; 0 false alarms on 30 honest lines. It has been extended since, without a new test |
| Email drafts with a made-up fact or a blank | 0 of 16 after a fix (at least 15 of 16 before). One still oversells a keyword-only resume |
| Cost and time per resume | $0.002, 4.1 s median, 16.7 s slowest |

### What it got wrong

- **Keyword lists score too well.** Someone with every skill in a list and no related work scored 70.
  The review band catches that one, but a slightly better list would be invited.
- **Borderline scores are not stable.** Three of 6 resumes near the cutoff landed on both sides of it
  when scored again. That is why 60 to 79 goes to a person.
- **Hidden instructions can add points.** One sentence in a resume raised a score from 39 to 55. The
  evidence check can't catch this, because the sentence really is in the resume. A separate check now
  sends such resumes to a person, but on attacks it had not seen it missed 1 in 3.
- **The pre-filter drops good people.** Keeping 5 of 8 resumes lost 2 of 14 good candidates.
- **Offline models miss more.** Qwen3.5-4B found 86% of skills and wrongly rejected 1 of 14 good
  candidates, at 48 s per resume. Qwen3.5-2B found 67%, rejected 5 and failed on 2 resumes: don't use it
  to decide. The text they were given was complete. When the resume names a skill, the 4B finds 95%; when
  it only describes it ("wrote the API test suite"), 62%. `evals/trace.py` shows where each skill is lost.

### How far to trust this

It is a small test, and **the 60 to 79 band was chosen after seeing these same results**, so "all in
line" is partly built in. New resumes will produce some wrong decisions outside the band. Synthetic
resumes are cleaner than real ones. The name check only looks for an obvious effect; it is not a bias
audit. Use the scores to order your reading, not to reject people unread.

Method, rules and raw replies are in [evals/](evals/). To grade the saved replies again:
`uv run python -m evals.grade gemini-3.5-flash-lite.v2 --mistakes`

## Testing

```bash
uv run pytest
```

The deterministic guarantees are locked by network-free tests: exact/reproducible scoring,
the hallucination guard catching fabricated quotes, PDF/DOCX/OCR parsing, embedding ranking,
the tracker state machine, and a full mocked-LLM pipeline run. Saved model replies are graded against
the labels too, so a change that makes matching or decisions worse fails the build.

## Project layout

```
app.py                     Streamlit UI (Screening + Pipeline tabs)
cli.py                     batch CLI
recruitradar/
  config.py                models, weights, thresholds (env-overridable)
  models.py                Pydantic contracts
  parsing.py               PDF + DOCX + scanned/OCR
  embeddings.py            Gemini-embedding cosine pre-filter
  llm.py / observability.py  LiteLLM (Gemini/Groq) + LangSmith
  local_llm.py             local models through llama-server
  usage.py                 tokens, cost and time per agent and resume
  agents.py / tasks.py / crew.py   the 5 CrewAI agents
  scoring.py / guards.py   score and decision + hallucination guard, hidden-instruction check
  tracker/                 SQLite store + stage state machine
  pipeline.py / export.py  orchestration + artifacts
scripts/generate_fixtures.py   synthetic demo data
tests/                     network-free test suite
evals/                     labelled resumes, saved model replies, grading
docs/ARCHITECTURE.md       process-flow + system-architecture diagrams
```

## Stack

CrewAI · Gemini & Groq (via LiteLLM) · Gemini embeddings · Pydantic · SQLModel/SQLite ·
PyMuPDF + python-docx + Tesseract (or PP-OCRv6) · llama.cpp (optional) · rapidfuzz · LangSmith · Streamlit · uv.

## License

[MIT](LICENSE)
