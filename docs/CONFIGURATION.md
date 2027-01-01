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
  only enables when every key your chosen models need is set. Local models need none.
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

Only the top-K get a question kit, so you don't spend LLM calls writing interview questions for
people you won't interview. Emails don't depend on this: everyone who is invited or rejected gets one.

- Code knob: `TOP_K`.

### Needs review between — default `60` and `80`
Who is decided automatically, and who waits for you.

- Score **≥ 80** → invite email, candidate lands in the `Shortlisted` stage.
- Score **60 to 79** → no email, `Needs review` stage: read the resume and decide.
- Score **< 60** → respectful rejection email, `Rejected` stage.
- Scoring **failed** (model error or unreadable resume) → no email, `Needs review` stage.
- **Suspicious text** → no email, `Needs review` stage, whatever the score. That means text aimed at the
  reviewer or the AI, or text in a PDF that a person can't see. The flag shows the text. It can be a false
  alarm, for example a pasted reference that says "this candidate", so read it before judging.

Why a band: the same resume can score up to 16 points differently from one run to the next, so a
single cutoff decides borderline people by luck. Move both ends to the same number to turn it off.

After you move someone to `Shortlisted` or `Rejected` on the Pipeline tab, screening them again does
not change it. The app does not write their email then, so write that one yourself.

Code knobs: `INVITE_THRESHOLD`, `REVIEW_THRESHOLD`. In the CLI: `--invite-threshold`, `--review-threshold`.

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
| `MAX_CONCURRENCY` | `5` | How many resumes are scored in parallel (1 with a local model). |
| `MAX_RESUME_FILES` | `200` | Largest batch accepted in one run (rejected up front if exceeded). |
| `MAX_FILE_MB` | `20` | Per-file size cap for resume / JD uploads. |
| `RR_REASONING_MODEL` | `gemini/gemini-3.8-flash` | Reasoning model (scoring, interview design). Free-tier keys should use `gemini/gemini-3.5-flash-lite`. |
| `RR_FAST_MODEL` | `groq/openai/gpt-oss-120b` | Fast model (JD analysis, outreach, tracker). |
| `RR_EMBEDDING_MODEL` | `gemini/gemini-embedding-001` | Model used for the pre-filter embeddings. |
| `RR_LOCAL_BASE_URL` | `http://127.0.0.1:8080/v1` | Server for models named `local/...`. |
| `RR_OCR_ENGINE` | `tesseract` | OCR for scanned PDFs: `tesseract`, `onnxruntime` or `paddle` (the last two run PP-OCRv6). |
| `RR_OCR_SIZE` | `small` | PP-OCRv6 size: `tiny`, `small` or `medium`. |

---

## Running offline

### Language model

Start a model with [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp`).
The first start downloads it (2.7 GB):

```bash
llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M --no-mmproj -c 8192 -np 1 --reasoning off
```

Then set both models in `.env`:

```
RR_REASONING_MODEL=local/qwen3.5-4b
RR_FAST_MODEL=local/qwen3.5-4b
```

With both set to `local/...`:

- No API key is needed, and no resume text is sent to Gemini or Groq.
- The embedding pre-filter is off, so **every** resume is scored, however many you upload.
- Resumes are scored one at a time.

`--reasoning off` matters: with thinking on, replies are slower and can be cut off.

Measured on the 24 synthetic resumes in `evals/`, labelled by Claude, on an M2 with 8 GB (2027-01-01):

| Model | File | Skills found | Good candidates wrongly rejected | Failed | Time per resume |
|---|---|---|---|---|---|
| Gemini flash-lite (cloud) | | 97% | 0 of 14 | 0 | 4 s |
| **Qwen3.5-4B** | 2.7 GB | 86% | 1 of 14 | 0 | 48 s |
| Qwen3.5-2B | 1.3 GB | 67% | 5 of 14 | 2 | 23 s |

Use the 4B. The 2B misses too much to decide about people. It was run with a slightly older scoring
prompt, so the comparison is not exact. In one full offline run, the 2B also left blanks such
as "[Company Name]" in an email; the email prompt has been fixed since, but read every email before
sending it.

### OCR for scans

| Engine | Install | Notes |
|---|---|---|
| `tesseract` | `brew install tesseract` | Fine for clean, straight scans |
| `onnxruntime` | `uv sync --extra ocr-onnx` | PP-OCRv6. Recommended; the `small` model comes with the package |
| `paddle` | `uv sync --extra ocr-paddle` | Same PP-OCRv6 models and accuracy, but slower and a 400 MB install |

The first use of any other size or engine downloads its model once (6 to 130 MB).

Measured on 9 synthetic resume pages on an M2 with 8 GB (2026-12-31), with ONNX Runtime:

| Model | Words read, clean page | Words read, phone-photo style | Time per page | Peak memory |
|---|---|---|---|---|
| PP-OCRv6 tiny | 98.5% | 88% | 0.4 s | 0.9 GB |
| PP-OCRv6 small | 99% | 95% | 0.9 s | 1.4 GB |
| PP-OCRv6 medium | 99% | 99% | 4.1 s | 2.3 GB |
| Tesseract | 98.5% | 7% | 0.5 s | 0.1 GB |
