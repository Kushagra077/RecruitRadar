"""Embedding pre-filter — the cheap first stage of the retrieve -> score funnel.

Embed the JD + every resume once, rank resumes by cosine similarity to the JD, and
deep-score only the top-M with the (expensive) multi-agent crew. This is what lets
the system scale to 200+ resumes without 200 LLM crews.

`rank_by_similarity` is a pure function (unit-tested with mock vectors); `embed_texts`
is the only part that touches the network.
"""

from __future__ import annotations

import numpy as np

from .config import EMBEDDING_MODEL, SHORTLIST_M
from .usage import calls_for


def embed_texts(texts: list[str], model: str = EMBEDDING_MODEL) -> list[list[float]]:
    """Embed a batch of texts via LiteLLM (provider-agnostic). Network call."""
    import litellm

    with calls_for("embedding"):
        resp = litellm.embedding(model=model, input=texts)
    # LiteLLM returns an object with `.data` (list of {"embedding": [...]}).
    return [row["embedding"] for row in resp["data"]]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def rank_by_similarity(
    query_vec: list[float], items: list[tuple[str, list[float]]]
) -> list[tuple[str, float]]:
    """Rank (key, vector) items by cosine similarity to query_vec, descending."""
    q = np.asarray(query_vec, dtype=float)
    scored = [(key, cosine(q, np.asarray(vec, dtype=float))) for key, vec in items]
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


def prefilter(
    jd_text: str,
    resumes: list[tuple[str, str]],
    top_m: int = SHORTLIST_M,
    model: str = EMBEDDING_MODEL,
) -> list[tuple[str, float]]:
    """Embed JD + resumes, return the top-M (key, similarity) to deep-score.

    `resumes` is a list of (key, resume_text). If there are already <= top_m resumes
    the network call is skipped and everything passes through (similarity 1.0).
    """
    if len(resumes) <= top_m:
        return [(key, 1.0) for key, _ in resumes]

    keys = [k for k, _ in resumes]
    vectors = embed_texts([jd_text] + [t for _, t in resumes], model=model)
    jd_vec, resume_vecs = vectors[0], vectors[1:]
    ranked = rank_by_similarity(jd_vec, list(zip(keys, resume_vecs)))
    return ranked[:top_m]
