from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass, field

from .config import Settings
from .pipeline import load_context
from .ranker import (
    W_LOCATION,
    W_SENIORITY,
    W_SKILL,
    W_TEXT,
    W_YEARS,
    find_violations,
    structured_score,
)
from .schemas import CandidateProfile, JobPosting, SENIORITY_ORDER


@dataclass
class Ablation:
    name: str
    weights: dict[str, float]
    dense_weight: float = 0.0
    drop_violations: bool = True
    metrics: dict[str, float] = field(default_factory=dict)


FULL = {"skills": W_SKILL, "location": W_LOCATION, "seniority": W_SENIORITY, "years": W_YEARS, "text": W_TEXT}

ABLATIONS = [
    Ablation("dense_only", {}, dense_weight=1.0, drop_violations=False),
    Ablation("dense_plus_violation_filter", {}, dense_weight=1.0, drop_violations=True),
    Ablation(
        "retrieval_plus_skills",
        {"skills": W_SKILL},
        dense_weight=0.45,
        drop_violations=True,
    ),
    Ablation("full_hybrid", FULL, dense_weight=0.45, drop_violations=True),
]


def _hybrid_score(
    candidate: CandidateProfile,
    job: JobPosting,
    retrieval: float,
    ablation: Ablation,
) -> float:
    dense = max(0.0, min(10.0, retrieval * 10.0))
    if ablation.weights:
        _, signals, _ = structured_score(candidate, job)
        struct_points = 0.0
        total_weight = 0.0
        for key, weight in ablation.weights.items():
            struct_points += weight * signals[key]
            total_weight += weight
        struct = 10.0 * struct_points / total_weight if total_weight else 0.0
    else:
        struct = 0.0
        total_weight = 0.0
    if ablation.weights:
        score = ablation.dense_weight * dense + (1 - ablation.dense_weight) * struct
    else:
        score = dense
    return max(0.0, min(10.0, score))


def _metrics_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked_ids[:k]
    hits = sum(1 for job_id in top if job_id in relevant)
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    rr = 0.0
    for rank_pos, job_id in enumerate(top, start=1):
        if job_id in relevant:
            rr = 1.0 / rank_pos
            break
    return {"precision": precision, "recall": recall, "mrr": rr}


def run(settings: Settings, k: int = 10, pool: int | None = None) -> dict:
    ctx = load_context(settings)
    pool = pool or settings.rerank_pool
    jobs = {job.id: job for job in ctx.store.jobs()}

    pairs: list[dict] = []
    with settings.eval_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    if not pairs:
        raise SystemExit(f"no eval pairs at {settings.eval_path}; run `python -m jobmatch.data_gen`")

    results: dict[str, dict[str, float]] = {}
    leakage: dict[str, float] = {}

    for ablation in ABLATIONS:
        p_at_k: list[float] = []
        r_at_k: list[float] = []
        mrr: list[float] = []
        leaked = 0
        total_returned = 0

        for pair in pairs:
            candidate = CandidateProfile.model_validate(pair["candidate"])
            relevant = set(pair["relevant_ids"])
            query = ctx.embedder.encode([candidate.to_query()])[0]
            retrieved = ctx.store.search(query, pool)

            scored: list[tuple[float, str]] = []
            for job_id, retrieval in retrieved:
                job = jobs.get(job_id)
                if job is None:
                    continue
                has_violation = bool(find_violations(candidate, job))
                if has_violation and ablation.drop_violations:
                    continue
                score = _hybrid_score(candidate, job, retrieval, ablation)
                if has_violation and ablation.drop_violations:
                    score -= 9.0
                scored.append((score, job_id))
            scored.sort(reverse=True)
            ranked_ids = [job_id for _, job_id in scored]

            metres = _metrics_at_k(ranked_ids, relevant, k)
            p_at_k.append(metres["precision"])
            r_at_k.append(metres["recall"])
            mrr.append(metres["mrr"])
            total_returned += min(k, len(ranked_ids))
            leaked += sum(1 for job_id in ranked_ids[:k] if find_violations(candidate, jobs[job_id]))

        ablation.metrics = {
            f"precision@{k}": round(statistics.fmean(p_at_k), 4),
            f"recall@{k}": round(statistics.fmean(r_at_k), 4),
            "mrr": round(statistics.fmean(mrr), 4),
        }
        results[ablation.name] = ablation.metrics
        leakage[ablation.name] = round(leaked / total_returned, 4) if total_returned else 0.0

    baseline = results["dense_only"][f"precision@{k}"]
    final = results["full_hybrid"][f"precision@{k}"]
    lift_pct = round((final - baseline) / baseline * 100, 1) if baseline else 0.0

    report = {
        "corpus": {"postings": len(jobs), "candidates": len(pairs), "pool": pool, "k": k},
        "ablation": results,
        "violation_leakage_in_top_k": leakage,
        "precision_lift_pct": lift_pct,
    }
    ctx.store.close()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval + ranking quality with ablations.")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--pool", type=int, default=None)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    report = run(Settings(), k=args.k, pool=args.pool)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        from pathlib import Path

        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
