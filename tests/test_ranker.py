from __future__ import annotations

import numpy as np
import pytest

from jobmatch.embeddings import TfidfSvdEmbedder, l2_normalize
from jobmatch.ranker import (
    build_reason,
    find_violations,
    rank,
    skill_overlap,
    structured_score,
)
from jobmatch.schemas import CandidateProfile, JobPosting, RerankResponse


def make_job(**overrides) -> JobPosting:
    base = dict(
        id="j1",
        title="LLM Engineer",
        company="Elip",
        location="Gurugram, IN",
        seniority="intern",
        min_years=0.0,
        skills=["Python", "RAG", "PostgreSQL"],
        description="Build LLM agents with tool use and retrieval.",
        cluster="llm_engineer",
    )
    base.update(overrides)
    return JobPosting(**base)


def make_candidate(**overrides) -> CandidateProfile:
    base = dict(
        headline="CSE student",
        wants="I want to build LLM agents with retrieval.",
        skills=["Python", "RAG"],
        years_experience=0.0,
        seniority="intern",
        locations_ok=["Gurugram"],
        must_avoid=["sales"],
    )
    base.update(overrides)
    return CandidateProfile(**base)


def test_l2_normalize_gives_unit_rows():
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = l2_normalize(matrix)
    assert pytest.approx(np.linalg.norm(out[0]), abs=1e-6) == 1.0
    assert np.allclose(out[1], 0.0)


def test_embedder_similarity_orders_correctly():
    docs = [
        "python rag vector database llm agent retrieval",
        "kotlin android mobile jetpack compose",
        "figma user research wireframing prototype",
    ]
    embedder = TfidfSvdEmbedder(dim=8).fit(docs)
    vecs = embedder.encode(docs)
    query = embedder.encode(["llm retrieval agent"])[0]
    scores = vecs @ query
    assert scores[0] == scores.max()


def test_embedder_handles_empty_query():
    embedder = TfidfSvdEmbedder(dim=4).fit(["alpha beta", "gamma delta"])
    assert embedder.encode([]).shape[0] == 0


def test_skill_overlap_not_punished_by_long_job_skill_lists():
    candidate = make_candidate(skills=["Python", "RAG"])
    job = make_job(skills=["Python", "RAG", "Go", "Rust", "K8s", "Terraform", "C++"])
    overlap, matched = skill_overlap(candidate, job)
    assert overlap == 1.0
    assert set(matched) == {"Python", "RAG"}


def test_violation_detected_for_must_avoid_phrase():
    candidate = make_candidate(must_avoid=["cold calling"])
    job = make_job(description="Outbound sales and cold calling role.")
    assert find_violations(candidate, job) == ["cold calling"]


def test_violation_not_triggered_by_substring():
    candidate = make_candidate(must_avoid=["sales"])
    job = make_job(description="We build wholesale tooling for retail.")
    assert find_violations(candidate, job) == []


def test_violations_are_dropped_from_results():
    jobs = {
        "ok": make_job(id="ok", skills=["Python", "RAG"]),
        "spam": make_job(id="spam", description="cold calling sales role", cluster="sales"),
    }
    retrieved = [("ok", 0.7), ("spam", 0.95)]
    results = rank(make_candidate(), retrieved, jobs, top_k=5)
    assert [r.id for r in results] == ["ok"]


def test_seniority_gap_penalises_but_keeps_job():
    candidate = make_candidate(seniority="intern")
    intern, _, _ = structured_score(candidate, make_job(seniority="intern"))
    senior, _, _ = structured_score(candidate, make_job(seniority="senior"))
    assert intern > senior


def test_location_remote_counts_as_acceptable():
    candidate = make_candidate(locations_ok=["Gurugram"])
    _, signals, _ = structured_score(candidate, make_job(location="Remote (IN)"))
    assert signals["location"] >= 0.8


def test_reason_mentions_a_concrete_skill():
    candidate = make_candidate(skills=["Python", "RAG"])
    job = make_job(skills=["Python", "RAG"])
    _, signals, matched = structured_score(candidate, job)
    reason = build_reason(candidate, job, signals, matched)
    assert "Python" in reason or "RAG" in reason
    assert reason.endswith(".")


def test_reason_falls_back_without_evidence():
    candidate = make_candidate(wants="", headline="", skills=[], locations_ok=[])
    job = make_job(skills=[], cluster="")
    _, signals, matched = structured_score(candidate, job)
    reason = build_reason(candidate, job, signals, matched)
    assert "Adjacent" in reason or reason.endswith(".")


def test_rerank_schema_rejects_out_of_range_score():
    with pytest.raises(Exception):
        RerankResponse.model_validate({"items": [{"id": "a", "score": 42, "reason": "x"}]})


def test_rerank_schema_requires_reason():
    with pytest.raises(Exception):
        RerankResponse.model_validate({"items": [{"id": "a", "score": 5}]})


def test_rank_orders_by_score_descending():
    jobs = {
        "a": make_job(id="a", skills=["Python", "RAG"]),
        "b": make_job(id="b", skills=["Figma"], location="Chennai, IN"),
    }
    results = rank(make_candidate(), [("a", 0.9), ("b", 0.2)], jobs, top_k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
