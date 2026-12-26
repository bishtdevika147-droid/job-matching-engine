from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import httpx
from pydantic import ValidationError

from .schemas import CandidateProfile, JobPosting, MatchResult, RerankItem, RerankResponse

log = logging.getLogger(__name__)

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

SYSTEM_PROMPT = """You rank job postings for one candidate.

Rules:
- Judge fit on what the candidate said they want and can already do. Do not reward prestige.
- A posting that matches a hard "never take" constraint scores 0 regardless of fit.
- The reason must be one sentence, under 30 words, plain English, and cite concrete evidence
  from the posting (a named skill, the location, the seniority). No praise, no filler.
- Reason must address the candidate as "you".
- Score 0-10: 10 = clearly worth their time, 0 = would be a wasted application."""

TOOL_SCHEMA = {
    "name": "submit_ranking",
    "description": "Submit one score and one-sentence reason per job id. Every input id must appear exactly once.",
    "input_schema": {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "score": {"type": "number", "minimum": 0, "maximum": 10},
                        "reason": {"type": "string", "maxLength": 240},
                    },
                    "required": ["id", "score", "reason"],
                },
            }
        },
        "required": ["items"],
    },
}


@dataclass
class _Attempt:
    response: RerankResponse
    input_tokens: int
    output_tokens: int


class RuleBasedReranker:
    """No-network baseline. Reuses the deterministic reasons from ranker.rank()."""

    name = "rules"

    def rerank(self, candidate: CandidateProfile, results: list[MatchResult]) -> list[MatchResult]:
        return results

    @property
    def usage(self) -> dict[str, int]:
        return {"input_tokens": 0, "output_tokens": 0, "requests": 0}


class AnthropicReranker:
    """LLM re-ranking with tool-use structured output, schema validation and retry.

    Only the retrieved candidates are sent (bounded cost). On any failure the
    caller keeps the deterministic ranking, so a bad model response can never
    produce an empty result set.
    """

    name = "claude"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-5",
        max_retries: int = 2,
        timeout: float = 45.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("AnthropicReranker requires an API key")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout)
        self._usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}

    @property
    def usage(self) -> dict[str, int]:
        return dict(self._usage)

    def _payload(self, candidate: CandidateProfile, results: list[MatchResult], nudge: str = "") -> dict:
        postings = [
            {
                "id": r.id,
                "title": r.title,
                "company": r.company,
                "location": r.location,
                "seniority": r.seniority,
                "skills": r.skills[:12],
                "retrieval_score": r.retrieval_score,
            }
            for r in results
        ]
        candidate_block = {
            "headline": candidate.headline,
            "wants": candidate.wants,
            "skills": candidate.skills,
            "years_experience": candidate.years_experience,
            "seniority": candidate.seniority,
            "locations_ok": candidate.locations_ok,
            "must_avoid": candidate.must_avoid,
        }
        user = (
            "Candidate:\n"
            + json.dumps(candidate_block, indent=2)
            + "\n\nPostings to rank:\n"
            + json.dumps(postings, indent=2)
        )
        if nudge:
            user += "\n\n" + nudge
        return {
            "model": self.model,
            "max_tokens": 2048,
            "temperature": 0,
            "system": SYSTEM_PROMPT,
            "tools": [TOOL_SCHEMA],
            "tool_choice": {"type": "tool", "name": "submit_ranking"},
            "messages": [{"role": "user", "content": user}],
        }

    def _attempt(self, candidate: CandidateProfile, results: list[MatchResult], nudge: str = "") -> _Attempt:
        resp = self._client.post(
            ANTHROPIC_URL,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            },
            json=self._payload(candidate, results, nudge),
        )
        resp.raise_for_status()
        body = resp.json()
        self._usage["requests"] += 1
        self._usage["input_tokens"] += int(body.get("usage", {}).get("input_tokens", 0))
        self._usage["output_tokens"] += int(body.get("usage", {}).get("output_tokens", 0))

        tool_input = None
        for block in body.get("content", []):
            if block.get("type") == "tool_use" and block.get("name") == "submit_ranking":
                tool_input = block.get("input")
                break
        if tool_input is None:
            raise ValueError("model returned no submit_ranking tool call")

        parsed = RerankResponse.model_validate(tool_input)
        expected = {r.id for r in results}
        returned = [item.id for item in parsed.items]
        if set(returned) != expected:
            raise ValueError(
                f"id mismatch: missing={sorted(expected - set(returned))} "
                f"unexpected={sorted(set(returned) - expected)}"
            )
        if len(returned) != len(set(returned)):
            raise ValueError("duplicate ids in model response")
        return _Attempt(parsed, self._usage["input_tokens"], self._usage["output_tokens"])

    def rerank(self, candidate: CandidateProfile, results: list[MatchResult]) -> list[MatchResult]:
        if not results:
            return results
        by_id = {r.id: r for r in results}
        nudge = ""
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                parsed = self._attempt(candidate, results, nudge).response
                return self._apply(results, parsed, by_id)
            except (httpx.HTTPError, ValidationError, ValueError) as exc:
                last_error = exc
                log.warning("rerank attempt %d/%d failed: %s", attempt + 1, self.max_retries + 1, exc)
                nudge = (
                    f"Your previous reply was rejected: {exc}. "
                    "Return exactly one item per id above, no extra ids, all scores 0-10."
                )
        log.error("using deterministic ranking; last error: %s", last_error)
        return results

    @staticmethod
    def _apply(
        results: list[MatchResult],
        parsed: RerankResponse,
        by_id: dict[str, MatchResult],
    ) -> list[MatchResult]:
        judged: dict[str, RerankItem] = {item.id: item for item in parsed.items}
        out: list[MatchResult] = []
        for result in results:
            item = judged.get(result.id)
            if item is None:
                out.append(result)
                continue
            merged = result.model_copy(
                update={
                    "score": round(0.5 * item.score + 0.5 * result.score, 3),
                    "rerank_score": round(item.score, 3),
                    "reason": item.reason.strip(),
                }
            )
            out.append(merged)
        out.sort(key=lambda r: r.score, reverse=True)
        return out


def get_reranker(api_key: str | None, model: str):
    if api_key:
        return AnthropicReranker(api_key=api_key, model=model)
    return RuleBasedReranker()
