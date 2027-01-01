"""The offline option: local models through llama-server, and PP-OCRv6 for scans."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import httpx
import pytest

from recruitradar import config, crew, llm, local_llm, parsing, pipeline
from recruitradar.models import CandidateScore, JobCriteria, ResumeScoreDraft
from recruitradar.parsing import ParsedDocument, parse_document
from recruitradar.usage import UsageCounter

SCORE = CandidateScore(
    candidate_name="A", source_file="a.pdf", total_score=80, criteria=[], skill_matches=[], summary="s"
)


def test_a_local_model_is_held_to_the_schema_and_its_reply_reaches_the_agent(monkeypatch):
    sent = []

    def server(url, json, timeout):
        sent.append((url, json))
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "id": "1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": '{"next_action": "Call", "follow_up_note": "Friday"}'}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        })

    monkeypatch.setattr(llm, "FAST_MODEL", "local/test-model")
    monkeypatch.setattr(local_llm.httpx, "post", server)
    with UsageCounter() as usage:
        assert crew.tracker_guidance(SCORE, "shortlisted").next_action == "Call"

    url, body = sent[0]
    assert url == f"{config.LOCAL_BASE_URL}/chat/completions"
    assert body["response_format"]["type"] == "json_schema"
    assert set(body["response_format"]["json_schema"]["schema"]["properties"]) == {"next_action", "follow_up_note"}
    assert body["temperature"] == 0 and "tools" not in body
    assert body["max_tokens"] == local_llm.MAX_REPLY_TOKENS
    totals = usage.summary()
    assert (totals["llm_calls"], totals["prompt_tokens"], totals["cost_usd"]) == (1, 7, 0)


def test_the_schema_stops_a_small_model_from_repeating_the_criteria():
    criteria = ResumeScoreDraft.model_json_schema()["properties"]["criteria"]
    assert (criteria["minItems"], criteria["maxItems"]) == (4, 4)


def _config(**env) -> dict:
    code = (
        "import json; from recruitradar import config as c; "
        "print(json.dumps([c.OFFLINE, c.EMBEDDING_MODEL, c.MAX_CONCURRENCY, c.missing_keys()]))"
    )
    env = {**os.environ, "GEMINI_API_KEY": "", "GROQ_API_KEY": "", "RR_EMBEDDING_MODEL": "", **env}
    env = {k: v for k, v in env.items() if v is not None}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_offline_needs_no_keys_and_only_the_keys_in_use_are_asked_for():
    local = "local/qwen"
    assert _config(RR_REASONING_MODEL=local, RR_FAST_MODEL=local) == [True, "", 1, []]
    assert _config(RR_REASONING_MODEL="gemini/x", RR_FAST_MODEL=local)[3] == ["GEMINI_API_KEY"]
    assert _config(RR_REASONING_MODEL="gemini/x", RR_FAST_MODEL="groq/x")[2:] == [5, ["GEMINI_API_KEY", "GROQ_API_KEY"]]


def test_offline_never_sends_resumes_to_the_embedding_service(monkeypatch):
    monkeypatch.setattr(pipeline, "EMBEDDING_MODEL", "")
    monkeypatch.setattr("recruitradar.embeddings.embed_texts", lambda *a, **k: pytest.fail("must not embed"))
    monkeypatch.setattr(crew, "analyze_jd", lambda jd: JobCriteria(title="T", must_have_skills=["Python"]))
    resumes = [ParsedDocument(source_file=f"{i}.pdf", guessed_name=str(i), text=" ") for i in range(3)]
    result = pipeline.run_screening("JD", resumes, shortlist_m=1)
    assert len(result.results) == 3 and result.screened_out == []
    assert any(w.startswith("embedding-prefilter-off") for w in result.manifest["warnings"])


def test_ppocr_reads_a_scan(monkeypatch, resumes_dir):
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(parsing, "OCR_ENGINE", "onnxruntime")
    doc = parse_document(resumes_dir / "tom_becker_scan.pdf")
    assert doc.flags == ["scanned-ocr"]
    assert doc.guessed_name == "Tom Becker"
    assert "Trained PyTorch models for image classification" in doc.text


def test_a_missing_ocr_engine_is_flagged(monkeypatch, resumes_dir):
    def missing(engine, size):
        raise ImportError(engine)

    monkeypatch.setattr(parsing, "_ocr_reader", missing)
    assert "ocr-unavailable" in parse_document(resumes_dir / "tom_becker_scan.pdf").flags
