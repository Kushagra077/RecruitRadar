# RecruitRadar — Architecture

RecruitRadar is a multi-agent resume-screening pipeline. A job description and a
batch of resumes go in; a ranked shortlist, evidence-backed scores, tailored
interview kits, drafted outreach emails, and a persistent candidate pipeline come
out.

Two deliberate design choices shape everything below:

1. **Two-tier LLM routing** — Google **Gemini** handles reasoning (scoring,
   interview design); **Groq** handles the fast/cheap work (JD parsing, outreach,
   tracker). Both are routed through **CrewAI → LiteLLM**, which also makes every
   call traceable in LangSmith once tracing is enabled (optional, off by default).
2. **Scores are a hybrid, not raw LLM output** — skill scores are recomputed
   deterministically from *evidence-validated* matches (a hallucination guard
   drops any skill whose quote isn't actually in the resume), and only
   experience/culture keep the model's judgment. This is the project's answer to
   "how do you stop the AI from inventing qualifications?"

---

## Process flow

What happens from input to output, mapped to `pipeline.run_screening()`.

```mermaid
flowchart TD
    IN["📥 Inputs<br/><small>Job description + resumes (PDF · DOCX · scanned/OCR)</small>"]

    IN --> P["parse_document()<br/><small>text extraction · OCR for scanned PDFs</small>"]

    P --> S1["1 · JD Analysis<br/><small>JD Analyst agent — Groq</small><br/><small>prose → must/nice skills, years, culture</small>"]
    S1 --> S2["2 · Embedding pre-filter<br/><small>Gemini embeddings · cosine top-M</small><br/><small>drop obvious non-matches, no LLM call</small>"]
    S2 --> S3["3 · Score shortlist (concurrent ×5)<br/><small>Resume Scorer — Gemini</small><br/><small>per-skill matches + evidence quotes</small>"]

    S3 --> G{"Hallucination guard<br/><small>quote actually in resume? (fuzz ≥ 85)</small>"}
    G -->|"evidence holds"| AGG["Deterministic re-score<br/><small>skill % from validated matches<br/>+ weighted aggregate → 0–100</small>"]
    G -->|"fabricated → drop + flag"| AGG

    AGG --> D{"Decision<br/><small>≥ 80 invite · 60–79 a person · &lt; 60 reject</small><br/><small>hidden or AI-directed text, or failed scoring → a person</small>"}
    AGG --> S4A["4a · Interview kits (top-K)<br/><small>Interview Designer — Gemini</small>"]
    D -->|"invite or reject"| S4B["4b · Outreach<br/><small>Outreach Drafter — Groq</small>"]
    D -->|"needs review: no email"| S5

    S4A --> S5["5 · Tracker<br/><small>Tracker agent — Groq → SQLite</small><br/><small>stage + next action, persisted</small>"]
    S4B --> S5

    S5 --> OUT["📤 Outputs<br/><small>ranked.csv · drafts.zip · manifest.json<br/>+ Pipeline board (Streamlit)</small>"]
```

| Stage | Agent / step | Model tier | Output |
|-------|--------------|-----------|--------|
| 1 | JD Analyst | Groq (fast) | `JobCriteria` — skills, years, culture signals |
| 2 | Embedding pre-filter | Gemini embeddings | top-M shortlist (cosine) |
| 3 | Resume Scorer + guard | Gemini (reasoning) | `CandidateScore` (evidence-gated) |
| 4a | Interview Designer | Gemini (reasoning) | `InterviewKit` (top-K only) |
| – | `scoring.decide` | none | invite, reject or needs review |
| 4b | Outreach Drafter | Groq (fast) | `OutreachEmail` (invite/reject only) |
| 5 | Tracker | Groq → SQLite | stage + next action, persisted |

---

## System architecture

How the modules fit together across layers.

```mermaid
flowchart TB
    subgraph UI["Interface layer"]
        APP["app.py<br/><small>Streamlit — Screening + Pipeline tabs</small>"]
        CLI["cli.py<br/><small>batch CLI</small>"]
    end

    subgraph ORC["Orchestration · recruitradar/"]
        PIPE["pipeline.py<br/><small>run_screening — 5-stage flow</small>"]
        PARSE["parsing.py<br/><small>PDF/DOCX/OCR</small>"]
        EMB["embeddings.py<br/><small>cosine pre-filter</small>"]
        GUARD["guards.py<br/><small>evidence + hidden-instruction checks</small>"]
        SCORE["scoring.py<br/><small>weighted aggregate + decision</small>"]
    end

    subgraph AGENTS["Agent layer · CrewAI"]
        CREW["crew.py · agents.py · tasks.py<br/><small>JD Analyst · Resume Scorer · Interview Designer · Outreach Drafter · Tracker</small>"]
    end

    subgraph LLM["Model routing"]
        LITE["llm.py → LiteLLM"]
        GEM["Gemini<br/><small>reasoning + embeddings</small>"]
        GROQ["Groq<br/><small>fast / cheap</small>"]
        LOCAL["local_llm.py → llama-server<br/><small>optional, replaces both</small>"]
    end

    subgraph DATA["State & artifacts"]
        DB[("SQLite<br/><small>tracker/store.py</small>")]
        OUTPUTS["outputs/<br/><small>export.py — csv/drafts/manifest</small>"]
    end

    OBS["observability.py<br/><small>LangSmith tracing (optional)</small>"]

    APP --> PIPE
    CLI --> PIPE
    PIPE --> PARSE
    PIPE --> EMB
    PIPE --> CREW
    PIPE --> GUARD
    PIPE --> SCORE
    CREW --> LITE
    LITE --> GEM
    LITE --> GROQ
    LITE -.optional.-> LOCAL
    EMB --> GEM
    PIPE --> DB
    PIPE --> OUTPUTS
    APP --> DB
    LITE -.trace.-> OBS
```

### Module reference

| Module | Responsibility |
|--------|----------------|
| `app.py` | Streamlit UI — upload, run, review, kanban pipeline board |
| `cli.py` | Headless batch entry point |
| `pipeline.py` | Orchestrates parse → pre-filter → score → generate → track → export |
| `crew.py` / `agents.py` / `tasks.py` | CrewAI agent + task assembly (one-task crews, fanned out) |
| `llm.py` | LLM factory — Gemini vs Groq, forced through LiteLLM (`is_litellm=True`) |
| `local_llm.py` | `local/...` models on your own machine, through llama-server |
| `parsing.py` | PDF / DOCX text extraction; Tesseract or PP-OCRv6 for scanned PDFs; flags text a person can't see |
| `embeddings.py` | Gemini-embedding cosine pre-filter (top-M funnel) |
| `guards.py` | Hallucination guard — fuzzy-match evidence quotes against resume text; finds text aimed at the reviewer |
| `scoring.py` | Deterministic weighted aggregation → 0–100 total, and the decision: invite, reject or needs review |
| `models.py` | Pydantic schemas for every typed agent output |
| `tracker/` | SQLite-backed candidate state machine (stages, outreach status) |
| `export.py` | `ranked.csv`, per-candidate markdown drafts, run manifest |
| `usage.py` | Tokens, cost, call time and waiting per call, agent and resume, for the manifest |
| `observability.py` | Optional LangSmith tracing hooks |
| `config.py` | Central config — models, weights, thresholds, env overrides |

---

## Configuration knobs

Defaults live in `recruitradar/config.py`. `RR_...` knobs can be set in `.env`; the shortlist, top-K,
review band and weights in the Streamlit sidebar. Full guide: [CONFIGURATION.md](CONFIGURATION.md).

| Knob | Default | Effect |
|------|---------|--------|
| `SHORTLIST_M` | 25 | How many resumes survive the embedding pre-filter into deep scoring |
| `TOP_K` | 5 | How many top candidates get interview kits |
| `INVITE_THRESHOLD` | 80 | Score at/above which a candidate is invited |
| `REVIEW_THRESHOLD` | 60 | From here up to the invite threshold a person decides; below is a rejection |
| `EVIDENCE_FUZZ_THRESHOLD` | 85 | rapidfuzz cutoff for the hallucination guard |
| `MAX_CONCURRENCY` | 5 (1 with a local model) | Resumes scored in parallel |
| `RR_REASONING_MODEL` | `gemini/gemini-3.8-flash` | Reasoning model (scoring, interview design) |
| `RR_FAST_MODEL` | `groq/openai/gpt-oss-120b` | Fast model (JD, outreach, tracker) |
| `RR_EMBEDDING_MODEL` | `gemini/gemini-embedding-001` (off when both models are local) | Pre-filter embeddings |
| `RR_LOCAL_BASE_URL` | `http://127.0.0.1:8080/v1` | Server for `local/...` models |
| `RR_OCR_ENGINE` / `RR_OCR_SIZE` | `tesseract` / `small` | OCR for scanned PDFs |
