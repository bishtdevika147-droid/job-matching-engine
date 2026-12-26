from __future__ import annotations

import logging
from dataclasses import dataclass

import joblib
import numpy as np

from .config import Settings
from .embeddings import get_embedder
from .llm import get_reranker
from .ranker import rank
from .schemas import CandidateProfile, JobPosting, MatchResult
from .store import connect

log = logging.getLogger(__name__)


@dataclass
class MatchContext:
    settings: Settings
    store: object
    embedder: object


def build_index(settings: Settings, embed_dir: str | None = None) -> dict[str, int]:
    """Read jobs.jsonl, fit the embedder, write embeddings to the vector store."""
    import json

    settings.ensure_dirs()
    jobs: list[JobPosting] = []
    with settings.jobs_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                jobs.append(JobPosting.model_validate_json(line))
    if not jobs:
        raise SystemExit(f"no jobs found at {settings.jobs_path}; run `python -m jobmatch.data_gen` first")

    embedder = get_embedder(settings.embedder, settings.embed_dim)
    docs = [job.to_document() for job in jobs]
    embedder.fit(docs)
    vectors = embedder.encode(docs)

    # Persist the fitted embedder. Refitting SVD on every query would cost
    # minutes; loading the fitted one makes startup ~1s.
    joblib.dump(embedder, settings.embedder_path)

    store = connect(settings)
    store.reset()
    store.set_meta("embedder", embedder.signature)
    store.set_meta("dim", str(settings.embed_dim))
    store.set_meta("count", str(len(jobs)))
    store.add(jobs, vectors)
    log.info("indexed %d postings with %s", len(jobs), embedder.signature)
    result = {"jobs": len(jobs), "dim": int(vectors.shape[1])}
    store.close()
    return result


def load_context(settings: Settings) -> MatchContext:
    store = connect(settings)
    signature = store.get_meta("embedder")
    if signature is None:
        raise SystemExit("index is empty; run `python -m jobmatch index` first")

    # Load the embedder that was fitted during indexing. This must not be
    # refitted: the stored job vectors live in the space it defines, and a
    # refit is both slow and only reproducible if the corpus is identical.
    if not settings.embedder_path.exists():
        raise SystemExit(
            f"fitted embedder missing at {settings.embedder_path}. Re-run `python -m jobmatch index`."
        )
    embedder = joblib.load(settings.embedder_path)
    if embedder.signature != signature:
        raise SystemExit(
            f"embedder mismatch: index built with {signature}, loaded {embedder.signature}. Re-index."
        )
    return MatchContext(settings=settings, store=store, embedder=embedder)


def match(
    ctx: MatchContext,
    candidate: CandidateProfile,
    *,
    top_k: int = 10,
    use_llm: bool = True,
) -> tuple[list[MatchResult], dict[str, int]]:
    """Retrieve a wide pool by embedding similarity, then re-rank and explain."""
    settings = ctx.settings
    query_vec = ctx.embedder.encode([candidate.to_query()])[0]
    pool = max(settings.rerank_pool, top_k)
    retrieved = ctx.store.search(query_vec, pool)

    jobs = {job.id: job for job in ctx.store.jobs()}
    results = rank(candidate, retrieved, jobs, top_k=pool)

    usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
    if use_llm and results:
        reranker = get_reranker(settings.anthropic_api_key, settings.anthropic_model)
        results = reranker.rerank(candidate, results)
        usage = reranker.usage
    return results[:top_k], usage


def explain_group(results: list[MatchResult], limit: int = 5) -> str:
    lines = []
    for i, r in enumerate(results[:limit], 1):
        lines.append(f"{i}. {r.title} @ {r.company} ({r.location}, {r.seniority})  score={r.score:.2f}")
        lines.append(f"   why: {r.reason}")
    return "\n".join(lines)


def _unused_numpy_guard() -> None:  # keeps numpy imported for type checkers in tests
    _ = np
