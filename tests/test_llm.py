from __future__ import annotations

import httpx
import numpy as np
import pytest

from jobmatch.llm import AnthropicReranker, RuleBasedReranker, get_reranker
from jobmatch.schemas import CandidateProfile, MatchResult

CANDIDATE = CandidateProfile(
    headline="student",
    wants="llm agents",
    skills=["Python", "RAG"],
    seniority="intern",
)


def make_results(n: int = 2) -> list[MatchResult]:
    return [
        MatchResult(
            id=f"j{i}",
            title=f"Engineer {i}",
            company="C",
            location="Gurugram, IN",
            seniority="intern",
            score=5.0,
            retrieval_score=0.5,
            rerank_score=5.0,
            reason=f"deterministic {i}",
            skills=["Python"],
        )
        for i in range(n)
    ]


def tool_response(items: list[dict], input_tokens: int = 100, output_tokens: int = 50) -> dict:
    return {
        "content": [
            {"type": "text", "text": "here"},
            {"type": "tool_use", "name": "submit_ranking", "input": {"items": items}},
        ],
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def client_returning(payloads: list[dict], status: int = 200) -> httpx.Client:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = min(calls["n"], len(payloads) - 1)
        calls["n"] += 1
        return httpx.Response(status, json=payloads[idx])

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_rules_reranker_is_identity_and_reports_zero_usage():
    results = make_results()
    out = RuleBasedReranker().rerank(CANDIDATE, results)
    assert [r.id for r in out] == [r.id for r in results]
    assert RuleBasedReranker().usage["requests"] == 0


def test_get_reranker_without_key_is_rules():
    assert isinstance(get_reranker(None, "claude"), RuleBasedReranker)


def test_get_reranker_with_key_is_anthropic():
    assert isinstance(get_reranker("sk-test", "claude"), AnthropicReranker)


def test_llm_output_overrides_reason_and_blends_score():
    results = make_results()
    client = client_returning([tool_response([
        {"id": "j0", "score": 9.0, "reason": "asks for RAG, which you use"},
        {"id": "j1", "score": 1.0, "reason": "no overlap with your stack"},
    ])])
    rr = AnthropicReranker("sk-test", client=client)
    out = rr.rerank(CANDIDATE, results)

    assert out[0].id == "j0"
    assert out[0].reason == "asks for RAG, which you use"
    assert out[0].score == pytest.approx(0.5 * 9.0 + 0.5 * 5.0)
    assert out[1].reason == "no overlap with your stack"
    assert rr.usage["requests"] == 1
    assert rr.usage["input_tokens"] == 100


def test_missing_id_triggers_retry_then_succeeds():
    bad = tool_response([{"id": "j0", "score": 9.0, "reason": "only one"}])
    good = tool_response([
        {"id": "j0", "score": 9.0, "reason": "ok"},
        {"id": "j1", "score": 2.0, "reason": "ok2"},
    ])
    client = client_returning([bad, good])
    rr = AnthropicReranker("sk-test", client=client, max_retries=2)
    out = rr.rerank(CANDIDATE, make_results())
    assert rr.usage["requests"] == 2
    assert out[0].reason == "ok"


def test_duplicate_ids_are_rejected():
    dup = tool_response([
        {"id": "j0", "score": 9.0, "reason": "a"},
        {"id": "j0", "score": 3.0, "reason": "b"},
    ])
    client = client_returning([dup])
    rr = AnthropicReranker("sk-test", client=client, max_retries=1)
    out = rr.rerank(CANDIDATE, make_results())
    # every attempt fails -> deterministic ranking survives
    assert [r.reason for r in out] == ["deterministic 0", "deterministic 1"]


def test_no_tool_call_falls_back_to_deterministic():
    payload = {"content": [{"type": "text", "text": "no tool"}], "usage": {"input_tokens": 1, "output_tokens": 1}}
    client = client_returning([payload])
    rr = AnthropicReranker("sk-test", client=client, max_retries=0)
    out = rr.rerank(CANDIDATE, make_results())
    assert out[0].reason == "deterministic 0"


def test_http_error_falls_back_to_deterministic():
    client = client_returning([{"error": "boom"}], status=500)
    rr = AnthropicReranker("sk-test", client=client, max_retries=1)
    out = rr.rerank(CANDIDATE, make_results())
    assert len(out) == 2
    assert out[0].reason == "deterministic 0"


def test_schema_violation_falls_back():
    bad = tool_response([{"id": "j0", "score": 99, "reason": "out of range"},
                         {"id": "j1", "score": 1, "reason": "x"}])
    client = client_returning([bad])
    rr = AnthropicReranker("sk-test", client=client, max_retries=0)
    out = rr.rerank(CANDIDATE, make_results())
    assert out[0].reason == "deterministic 0"


def test_empty_results_short_circuits_without_request():
    client = client_returning([tool_response([])])
    rr = AnthropicReranker("sk-test", client=client)
    assert rr.rerank(CANDIDATE, []) == []
    assert rr.usage["requests"] == 0


def test_requires_api_key():
    with pytest.raises(ValueError):
        AnthropicReranker("")
