"""Usage per agent and per resume. LiteLLM and CrewAI run for real, with canned replies
instead of the network, because their worker threads are what could lose the labels."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from types import SimpleNamespace

import litellm
import pytest

from recruitradar import crew
from recruitradar.models import CandidateScore
from recruitradar.usage import UsageCounter, calls_for

START = datetime(2026, 1, 1)
SUMMED = ("llm_calls", "failed_calls", "prompt_tokens", "completion_tokens", "cost_usd", "call_seconds", "wait_seconds")


def _call(reply="hello"):
    return litellm.completion(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response=reply
    )


def test_each_call_is_counted_once():
    reply = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))
    with UsageCounter() as usage:
        assert usage in litellm.success_callback and usage in litellm.failure_callback
        for call_id in ("a", "a", "b"):
            usage.log_success_event(
                {"litellm_call_id": call_id, "response_cost": 0.01}, reply, START, START + timedelta(seconds=2)
            )
    assert usage not in litellm.success_callback and usage not in litellm.failure_callback
    totals = usage.summary()
    assert {k: totals[k] for k in SUMMED} == {
        "llm_calls": 2, "failed_calls": 0, "prompt_tokens": 20, "completion_tokens": 10,
        "cost_usd": 0.02, "call_seconds": 4.0, "wait_seconds": 0,
    }


def test_concurrent_calls_keep_their_labels_and_agents_add_up_to_the_total():
    def work(i):
        with calls_for("scorer" if i % 2 else "drafter", f"r{i}.pdf"):
            _call()

    with UsageCounter() as usage:
        with calls_for("jd_analyst"):
            _call()
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(work, range(8)))

    s = usage.summary()
    assert {name: a["llm_calls"] for name, a in s["by_agent"].items()} == {"jd_analyst": 1, "scorer": 4, "drafter": 4}
    assert {name: r["llm_calls"] for name, r in s["by_resume"].items()} == {f"r{i}.pdf": 1 for i in range(8)}
    assert s["cost_usd"] > 0
    for key in SUMMED:
        assert sum(a[key] for a in s["by_agent"].values()) == pytest.approx(s[key]), key


def test_a_failed_call_is_recorded_with_its_time_and_no_cost():
    with UsageCounter() as usage, calls_for("scorer", "a.pdf"), pytest.raises(litellm.RateLimitError):
        _call(litellm.RateLimitError("slow down", llm_provider="groq", model="m"))
    s = usage.summary()
    assert (s["llm_calls"], s["failed_calls"], s["cost_usd"]) == (0, 1, 0)
    assert s["calls"][0]["error"] == "RateLimitError"
    assert s["by_agent"]["scorer"]["failed_calls"] == s["by_resume"]["a.pdf"]["failed_calls"] == 1


def test_waiting_is_the_gap_after_a_failed_try_by_the_same_caller():
    def log(agent, start, end, failed=False):
        kwargs = {"litellm_call_id": f"{agent}{start}", "exception": TimeoutError()}
        event = usage.log_failure_event if failed else usage.log_success_event
        with calls_for(agent, "a.pdf"):
            event(kwargs, None, START + timedelta(seconds=start), START + timedelta(seconds=end))

    usage = UsageCounter()
    log("scorer", 9, 10)  # reported out of order, as background threads can
    log("scorer", 0, 1, failed=True)
    log("scorer", 5, 6, failed=True)
    log("scorer", 30, 31)  # after a success, so not a wait
    log("drafter", 2, 3)
    s = usage.summary()
    assert s["by_agent"]["scorer"]["wait_seconds"] == s["wait_seconds"] == 4 + 3
    assert s["by_agent"]["drafter"]["wait_seconds"] == 0


def test_labels_and_waits_survive_crewai(monkeypatch):
    """CrewAI retries rate limits by itself, so the wait must be seen without our help."""
    real, tries = litellm.completion, []

    def canned(*args, **kwargs):
        tries.append(1)
        if len(tries) == 1:
            error = litellm.RateLimitError("rate limit", llm_provider="groq", model="m")
            return real(*args, **kwargs, mock_response=error)
        reply = {
            "name": kwargs["tools"][0]["function"]["name"],
            "arguments": '{"next_action": "Call", "follow_up_note": "Friday"}',
        }
        return real(
            *args, **kwargs, mock_response="", mock_tool_calls=[{"id": "1", "type": "function", "function": reply}]
        )

    monkeypatch.setattr(litellm, "completion", canned)
    score = CandidateScore(
        candidate_name="A", source_file="a.pdf", total_score=80, criteria=[], skill_matches=[], summary="s"
    )
    with UsageCounter() as usage:
        assert crew.tracker_guidance(score, "shortlisted").next_action == "Call"
    s = usage.summary()
    assert (s["llm_calls"], s["failed_calls"]) == (1, 1)
    assert s["wait_seconds"] > 0.5
    assert {(c["agent"], c["resume"]) for c in s["calls"]} == {("tracker", "a.pdf")}
