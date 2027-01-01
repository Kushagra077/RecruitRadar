"""Central configuration for RecruitRadar.

All knobs live here so model ids, scoring weights and thresholds can be tuned in
one place (and overridden via environment variables / the Streamlit sidebar).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESUMES_DIR = DATA_DIR / "resumes"
REAL_DIR = DATA_DIR / "real"
OUTPUTS_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "recruitradar.db"

# --- Models ----------------------------------------------------------------
# LiteLLM model strings (CrewAI routes through LiteLLM).
# Reasoning -> Gemini; speed/cheap -> Groq. Both env-overridable.
REASONING_MODEL = os.getenv("RR_REASONING_MODEL", "gemini/gemini-3.8-flash")
FAST_MODEL = os.getenv("RR_FAST_MODEL", "groq/openai/gpt-oss-120b")
# With both on this machine (``local/...``), resume text must not leave it, so the
# embedding pre-filter is off unless a model is set for it.
OFFLINE = REASONING_MODEL.startswith("local/") and FAST_MODEL.startswith("local/")
EMBEDDING_MODEL = os.getenv("RR_EMBEDDING_MODEL", "" if OFFLINE else "gemini/gemini-embedding-001")
# Where ``local/...`` models are served (llama-server, or anything OpenAI-compatible).
LOCAL_BASE_URL = os.getenv("RR_LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")

# Low temp on everything that must be reproducible; a touch of warmth for drafting.
# Today only local models get one, and always the scoring one: CrewAI leaves both out of its
# structured requests, and the Gemini models above do not accept a temperature.
SCORING_TEMPERATURE = 0.0
DRAFTING_TEMPERATURE = 0.3

# A local server answers one call at a time, and slowly.
_ANY_LOCAL = REASONING_MODEL.startswith("local/") or FAST_MODEL.startswith("local/")

# A hung provider call must not hang the run (LiteLLM's own default is 6000 s).
LLM_TIMEOUT_SECONDS = 300 if _ANY_LOCAL else 90
LLM_ATTEMPTS = 5      # tries per agent call when the provider is busy or rate-limited
MAX_RETRY_WAIT = 30   # seconds; the longest wait between two tries

# --- Scoring ---------------------------------------------------------------
# Default criterion weights (normalized to 1.0). Only the UI or caller may override
# these; the LLM never sets them.
DEFAULT_WEIGHTS: dict[str, float] = {
    "must_have_skills": 0.50,
    "experience": 0.25,
    "nice_to_have_skills": 0.15,
    "culture": 0.10,
}

# --- Pipeline thresholds ---------------------------------------------------
SHORTLIST_M = 25          # embedding pre-filter: deep-score only the top-M resumes
TOP_K = 5                 # generate interview kits only for the top-K scored candidates
INVITE_THRESHOLD = 80     # total_score >= this -> invite/shortlist
REVIEW_THRESHOLD = 60     # from here up to the invite threshold a person decides; below -> reject
EVIDENCE_FUZZ_THRESHOLD = 85  # rapidfuzz partial_ratio cutoff for the hallucination guard
MAX_CONCURRENCY = 1 if _ANY_LOCAL else 5  # bounded concurrency for per-resume scoring crews

# --- OCR for scanned PDFs --------------------------------------------------
OCR_ENGINE = os.getenv("RR_OCR_ENGINE", "tesseract")  # tesseract, or PP-OCRv6 on onnxruntime / paddle
OCR_SIZE = os.getenv("RR_OCR_SIZE", "small")          # PP-OCRv6 only: tiny, small or medium

# --- Input limits (reject oversized/abusive batches before a run) ----------
MAX_RESUME_FILES = 200    # most resumes accepted in a single screening batch
MAX_FILE_MB = 20          # per-file size cap (resumes + JD upload)

# --- Provider key helpers --------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "recruitradar")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower() == "true"


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Return weights scaled to sum to 1.0 (no-op if already normalized)."""
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    return {k: v / total for k, v in weights.items()}


def missing_keys() -> list[str]:
    """API keys that the chosen models need and that are not set."""
    models = (REASONING_MODEL, FAST_MODEL, EMBEDDING_MODEL)
    keys = {"gemini/": ("GEMINI_API_KEY", GEMINI_API_KEY), "groq/": ("GROQ_API_KEY", GROQ_API_KEY)}
    return [name for prefix, (name, key) in keys.items() if not key and any(m.startswith(prefix) for m in models)]


def provider_status() -> dict[str, bool]:
    """Which credentials are present — surfaced in the UI/CLI."""
    return {
        "gemini": bool(GEMINI_API_KEY),
        "groq": bool(GROQ_API_KEY),
        "langsmith": bool(LANGSMITH_API_KEY),
    }
