# RecruitRadar — Configuration Guide

A plain-English guide to every dial you can turn, aimed at someone *using* the app rather
than reading the code. Everything here lives in the **Streamlit sidebar** and is backed by
`recruitradar/config.py` (so the same knobs also work via `.env` or the batch CLI).

A useful mental model: the **first two controls decide how much compute you spend**, and the
**rest decide how candidates are judged and ranked**.

---

## Provider keys (status, not a control)

```
✅ Gemini   ✅ Groq   🔕 LangSmith
```

This line is a readout, not a setting:

- **✅ / ❌ Gemini, Groq** — whether each API key is present. The **Screen candidates** button
  only enables when both are ✅.
- **🔕 LangSmith** — tracing is currently off. It turns to ✅ when a `LANGSMITH_API_KEY` is set
  and `LANGSMITH_TRACING=true`.

---

## Run controls

### Shortlist size (pre-filter) — default `25`
How many resumes survive the **cheap embedding filter** and move on to **expensive deep
scoring**.

When you upload more resumes than this, RecruitRadar embeds them all, ranks them by similarity
to the job description, and only the **top N** get the full multi-agent scoring crew. The rest
are shown as *"screened out"* — listed but not deep-scored. This is the cost-control funnel that
lets the system handle 200 resumes without running 200 LLM crews.

- Upload **≤ 25** resumes → the filter is skipped; everyone is scored.
- Raise it to deep-score more candidates (more thorough, more API calls).
- Code knob: `SHORTLIST_M`.

### Interview kits (top-K) — default `5`
How many of the **highest-scored** candidates get interview questions generated (3 technical +
2 behavioral, tied to the rubric).

Everyone still gets an outreach email; only the top-K get a question kit — so you don't spend LLM
calls writing interview questions for people you won't interview.

- Code knob: `TOP_K`.

### Invite threshold — default `70`
The **score cutoff** for invite vs reject.

- Score **≥ 70** → invite email, candidate lands in the `Shortlisted` stage.
- Score **< 70** → respectful rejection email, `Rejected` stage.
- Scoring **failed** (model error or unreadable resume) → no email, `Needs review` stage.

This is the single dial that decides who advances. Code knob: `INVITE_THRESHOLD`.

---

## Criterion weights

These four sliders decide **how the final 0–100 score is composed**. The total is pure
arithmetic — `round(100 · Σ weightᵢ · raw_scoreᵢ)` — never a number the LLM makes up. They don't
have to sum to 1.0 in the UI; they're normalized before scoring (`normalize_weights`).

| Slider | Default | What it measures |
|--------|---------|------------------|
| **must_have_skills** | `0.50` | Fraction of required skills with *validated* evidence — this is where the hallucination guard runs. Half the score. |
| **experience** | `0.25` | Seniority / years of experience vs the JD requirement. |
| **nice_to_have_skills** | `0.15` | Fraction of bonus skills evidenced. |
| **culture** | `0.10` | Fit with the JD's stated culture / working-style signals. |

Drag a slider and the ranking re-weights live — e.g. push **must_have_skills** to `0.70` and
required skills dominate who rises to the top.

---

## Other knobs (code / `.env` only)

Not in the sidebar, but configurable in `recruitradar/config.py` or via environment variables:

| Knob | Default | Effect |
|------|---------|--------|
| `EVIDENCE_FUZZ_THRESHOLD` | `85` | How close a cited quote must match the resume for the hallucination guard to accept it (rapidfuzz score). Quotes under 12 characters must match as exact whole words. |
| `MAX_CONCURRENCY` | `5` | How many resumes are scored in parallel. |
| `MAX_RESUME_FILES` | `200` | Largest batch accepted in one run (rejected up front if exceeded). |
| `MAX_FILE_MB` | `20` | Per-file size cap for resume / JD uploads. |
| `RR_REASONING_MODEL` | `gemini/gemini-3.8-flash` | Reasoning model (scoring, interview design). Free-tier keys should use `gemini/gemini-3.5-flash-lite`. |
| `RR_FAST_MODEL` | `groq/openai/gpt-oss-120b` | Fast model (JD analysis, outreach, tracker). |
| `RR_EMBEDDING_MODEL` | `gemini/gemini-embedding-001` | Model used for the pre-filter embeddings. |
