"""Embedding pre-filter ranking is correct (pure, mock-vector tests — no network)."""

from __future__ import annotations

import numpy as np

from recruitradar.embeddings import cosine, prefilter, rank_by_similarity


def test_rank_orders_by_similarity():
    query = [1.0, 0.0, 0.0]
    items = [
        ("orthogonal", [0.0, 1.0, 0.0]),
        ("identical", [1.0, 0.0, 0.0]),
        ("close", [0.9, 0.1, 0.0]),
    ]
    ranked = rank_by_similarity(query, items)
    assert [k for k, _ in ranked] == ["identical", "close", "orthogonal"]
    assert ranked[0][1] > ranked[1][1] > ranked[2][1]


def test_cosine_zero_vector():
    assert cosine(np.array([0.0, 0.0]), np.array([1.0, 1.0])) == 0.0


def test_prefilter_passthrough_when_under_limit(monkeypatch):
    # With <= top_m resumes, no embedding/network call should happen.
    import recruitradar.embeddings as emb

    def _boom(*a, **k):
        raise AssertionError("embed_texts must not be called in passthrough")

    monkeypatch.setattr(emb, "embed_texts", _boom)
    resumes = [("a", "text a"), ("b", "text b")]
    out = prefilter("jd text", resumes, top_m=5)
    assert {k for k, _ in out} == {"a", "b"}
    assert all(sim == 1.0 for _, sim in out)


def test_prefilter_selects_top_m(monkeypatch):
    import recruitradar.embeddings as emb

    # Fake embeddings: first vector is the JD, rest are resumes.
    vecs = {
        "jd": [1.0, 0.0],
        "r1": [1.0, 0.0],   # most similar
        "r2": [0.7, 0.7],   # middling
        "r3": [0.0, 1.0],   # least similar
    }

    def fake_embed(texts, model=None):
        # texts == [jd, r1_text, r2_text, r3_text]
        return [vecs["jd"], vecs["r1"], vecs["r2"], vecs["r3"]]

    monkeypatch.setattr(emb, "embed_texts", fake_embed)
    resumes = [("r1", "t1"), ("r2", "t2"), ("r3", "t3")]
    out = prefilter("jd", resumes, top_m=2)
    assert [k for k, _ in out] == ["r1", "r2"]
