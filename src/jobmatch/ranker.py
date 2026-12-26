from __future__ import annotations

import re

from .schemas import SENIORITY_ORDER, CandidateProfile, JobPosting, MatchResult

_TOKEN = re.compile(r"[a-z0-9+#.]+")

# Weights for the structured stage. Tuned on the labelled eval set (see eval.py).
W_SKILL = 3.4
W_LOCATION = 1.6
W_SENIORITY = 1.5
W_YEARS = 1.0
W_TEXT = 0.8

VIOLATION_PENALTY = 9.0


def _norm(text: str) -> str:
    return " ".join(_TOKEN.findall(text.lower()))


def _token_set(items: list[str]) -> set[str]:
    tokens: set[str] = set()
    for item in items:
        tokens.update(_TOKEN.findall(item.lower()))
    return tokens


def skill_overlap(candidate: CandidateProfile, job: JobPosting) -> tuple[float, list[str]]:
    cand = _token_set(candidate.skills)
    if not cand:
        return 0.0, []
    matched: list[str] = []
    for skill in job.skills:
        tokens = set(_TOKEN.findall(skill.lower()))
        if tokens and tokens & cand:
            matched.append(skill)
    # Normalise by the smaller side so a 4-skill intern is not punished
    # for a posting that lists 15 technologies.
    denom = max(1, min(len(candidate.skills), max(1, len(job.skills))))
    return min(1.0, len(matched) / denom), matched


def location_score(candidate: CandidateProfile, job: JobPosting) -> float:
    if not candidate.locations_ok:
        return 0.5  # no preference expressed -> neutral
    wanted = {loc.lower() for loc in candidate.locations_ok}
    job_loc = job.location.lower()
    if any(w in job_loc for w in wanted):
        return 1.0
    if "remote" in job_loc:
        return 0.85
    if any(w in " ".join(wanted) for w in (job_loc,)):
        return 1.0
    return 0.0


def seniority_score(candidate: CandidateProfile, job: JobPosting) -> float:
    gap = SENIORITY_ORDER[job.seniority] - SENIORITY_ORDER[candidate.seniority]
    if gap < 0:
        return 0.55  # over-qualified for the posting: allowed but discouraged
    return {0: 1.0, 1: 0.7, 2: 0.15}.get(gap, 0.0)


def years_score(candidate: CandidateProfile, job: JobPosting) -> float:
    required = job.min_years
    if required <= 0:
        return 1.0
    have = candidate.years_experience
    if have >= required:
        return 1.0
    if required - have <= 1.0:
        return 0.6
    return 0.0


def text_affinity(candidate: CandidateProfile, job: JobPosting) -> float:
    wanted = _token_set([candidate.wants, candidate.headline]) - {
        "a", "an", "the", "and", "or", "to", "in", "of", "for", "with", "i", "want", "role", "job",
    }
    if not wanted:
        return 0.0
    job_tokens = _token_set([job.title, job.description, " ".join(job.skills)])
    return min(1.0, len(wanted & job_tokens) / max(1, len(wanted)))


def find_violations(candidate: CandidateProfile, job: JobPosting) -> list[str]:
    """Hard 'never take' constraints. These survive ranking; they filter."""
    if not candidate.must_avoid:
        return []
    haystack = _norm(
        " ".join([job.title, job.company, job.cluster, job.location, job.description, *job.skills])
    )
    violations: list[str] = []
    for avoid in candidate.must_avoid:
        phrase = _norm(avoid)
        if not phrase:
            continue
        if (" " in phrase and phrase in haystack) or (phrase in haystack.split()):
            violations.append(avoid)
    return violations


def structured_score(candidate: CandidateProfile, job: JobPosting) -> tuple[float, dict[str, float], list[str]]:
    overlap, matched = skill_overlap(candidate, job)
    signals = {
        "skills": overlap,
        "location": location_score(candidate, job),
        "seniority": seniority_score(candidate, job),
        "years": years_score(candidate, job),
        "text": text_affinity(candidate, job),
    }
    raw = (
        W_SKILL * signals["skills"]
        + W_LOCATION * signals["location"]
        + W_SENIORITY * signals["seniority"]
        + W_YEARS * signals["years"]
        + W_TEXT * signals["text"]
    )
    total_weight = W_SKILL + W_LOCATION + W_SENIORITY + W_YEARS + W_TEXT
    score = 10.0 * raw / total_weight
    if find_violations(candidate, job):
        score -= VIOLATION_PENALTY
    return max(0.0, min(10.0, score)), signals, matched


def _location_phrase(candidate: CandidateProfile, job: JobPosting) -> str | None:
    if not candidate.locations_ok:
        return None
    if location_score(candidate, job) >= 0.99:
        return f"it is based in {job.location}"
    if "remote" in job.location.lower():
        return "it can be done remotely"
    return None


def build_reason(
    candidate: CandidateProfile,
    job: JobPosting,
    signals: dict[str, float],
    matched: list[str],
) -> str:
    """Deterministic explanation, used as the fallback when no LLM is configured."""
    clauses: list[str] = []
    if matched:
        shown = ", ".join(matched[:3])
        clauses.append(f"it asks for {shown}, which you already use")
    if signals.get("text", 0) >= 0.25:
        clauses.append(f"the work matches what you said you want ({job.cluster or job.title})")
    loc = _location_phrase(candidate, job)
    if loc:
        clauses.append(loc)
    if signals.get("seniority", 0) >= 0.99 and candidate.seniority == job.seniority:
        clauses.append(f"it is pitched at {job.seniority} level, the level you are targeting")
    years = job.min_years
    if years > 0 and candidate.years_experience >= years:
        clauses.append(f"it needs {years:g}+ years and you have {candidate.years_experience:g}")

    if not clauses:
        return f"Adjacent to your profile: {job.title} at {job.company} in {job.location}."

    if len(clauses) == 1:
        return f"{job.title} at {job.company}: {clauses[0]}."
    head = ", ".join(clauses[:-1])
    return f"{job.title} at {job.company}: {head}, and {clauses[-1]}."


def rank(
    candidate: CandidateProfile,
    retrieved: list[tuple[str, float]],
    jobs_by_id: dict[str, JobPosting],
    *,
    top_k: int = 10,
    drop_violations: bool = True,
) -> list[MatchResult]:
    """Blend the retrieval score with structured signals and explain each result."""
    scored: list[tuple[float, float, JobPosting, dict[str, float], list[str]]] = []
    for job_id, retrieval in retrieved:
        job = jobs_by_id.get(job_id)
        if job is None:
            continue
        violations = find_violations(candidate, job)
        if violations and drop_violations:
            continue
        struct, signals, matched = structured_score(candidate, job)
        retrieval_10 = max(0.0, min(10.0, retrieval * 10.0))
        hybrid = 0.45 * retrieval_10 + 0.55 * struct
        if violations:
            hybrid -= VIOLATION_PENALTY
        scored.append((hybrid, retrieval, job, signals, matched))

    scored.sort(key=lambda row: row[0], reverse=True)

    results: list[MatchResult] = []
    for hybrid, retrieval, job, signals, matched in scored[:top_k]:
        results.append(
            MatchResult(
                id=job.id,
                title=job.title,
                company=job.company,
                location=job.location,
                seniority=job.seniority,
                score=round(max(0.0, hybrid), 3),
                retrieval_score=round(retrieval, 4),
                rerank_score=round(structured_score(candidate, job)[0], 3),
                reason=build_reason(candidate, job, signals, matched),
                signals={k: round(v, 3) for k, v in signals.items()},
                skills=job.skills,
            )
        )
    return results
