from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .pipeline import load_context, match
from .schemas import CandidateProfile, JobPosting, MatchResult

app = FastAPI(
    title="jobmatch",
    version="0.1.0",
    description="Semantic retrieval + LLM re-ranking over job postings.",
)

_settings = Settings()
_ctx: object | None = None


def get_ctx():
    global _ctx
    if _ctx is None:
        _ctx = load_context(_settings)
    return _ctx


class MatchRequest(BaseModel):
    candidate: CandidateProfile
    top_k: int = Field(default=10, ge=1, le=50)
    use_llm: bool = True


class MatchResponse(BaseModel):
    results: list[MatchResult]
    usage: dict[str, int]


@app.get("/health")
def health(ctx=Depends(get_ctx)) -> dict[str, object]:
    return {"status": "ok", "postings": len(ctx.store), "embedder": ctx.store.get_meta("embedder")}


@app.post("/match", response_model=MatchResponse)
def match_endpoint(req: MatchRequest, ctx=Depends(get_ctx)) -> MatchResponse:
    try:
        results, usage = match(ctx, req.candidate, top_k=req.top_k, use_llm=req.use_llm)
    except Exception as exc:  # surface as 500 with a readable message
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return MatchResponse(results=results, usage=usage)


@app.get("/jobs/{job_id}", response_model=JobPosting)
def get_job(job_id: str, ctx=Depends(get_ctx)) -> JobPosting:
    job = ctx.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job
