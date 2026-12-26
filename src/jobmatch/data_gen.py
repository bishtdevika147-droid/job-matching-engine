from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .config import Settings
from .schemas import CandidateProfile, JobPosting

CLUSTERS: dict[str, dict] = {
    "ml_engineer": {
        "titles": ["Machine Learning Engineer", "ML Engineer", "Applied Scientist", "AI Engineer"],
        "skills": ["Python", "PyTorch", "scikit-learn", "NumPy", "Pandas", "MLOps", "Feature Engineering"],
        "seniority": ["intern", "junior", "mid"],
        "blurb": "Train, evaluate and deploy models that run in production on real user traffic.",
    },
    "llm_engineer": {
        "titles": ["LLM Engineer", "AI Engineer, LLM Platform", "GenAI Engineer", "Applied LLM Engineer"],
        "skills": ["Python", "LLM APIs", "Prompt Engineering", "RAG", "Vector Databases", "Function Calling"],
        "seniority": ["intern", "junior", "mid"],
        "blurb": "Build LLM-powered agents with tool use, retrieval and structured outputs.",
    },
    "backend": {
        "titles": ["Backend Engineer", "Software Engineer, Backend", "Platform Engineer"],
        "skills": ["Python", "FastAPI", "PostgreSQL", "REST APIs", "Redis", "Docker"],
        "seniority": ["intern", "junior", "mid"],
        "blurb": "Own services end to end, from schema design to production deploy and on-call.",
    },
    "data": {
        "titles": ["Data Analyst", "Business Intelligence Analyst", "Data Scientist"],
        "skills": ["SQL", "Excel", "Tableau", "Python", "Pandas", "Statistics"],
        "seniority": ["intern", "junior"],
        "blurb": "Turn messy operational data into dashboards and decisions for the business.",
    },
    "frontend": {
        "titles": ["Frontend Engineer", "UI Engineer", "React Developer"],
        "skills": ["JavaScript", "TypeScript", "React", "CSS", "Next.js", "Accessibility"],
        "seniority": ["intern", "junior", "mid"],
        "blurb": "Build and polish the product surface users touch every day.",
    },
    "devops": {
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Infrastructure Engineer"],
        "skills": ["Linux", "Docker", "Kubernetes", "Terraform", "AWS", "CI/CD", "Bash"],
        "seniority": ["junior", "mid", "senior"],
        "blurb": "Keep build and deploy pipelines fast, and keep production up.",
    },
    "mobile": {
        "titles": ["Android Developer", "iOS Developer", "Mobile Engineer"],
        "skills": ["Kotlin", "Swift", "Jetpack Compose", "Flutter", "REST APIs"],
        "seniority": ["intern", "junior"],
        "blurb": "Ship consumer mobile features across the release cycle.",
    },
    "qa": {
        "titles": ["QA Engineer", "SDET", "Automation Test Engineer"],
        "skills": ["Selenium", "Playwright", "Pytest", "Java", "CI/CD"],
        "seniority": ["intern", "junior"],
        "blurb": "Build the automated suite that guards every release.",
    },
    "design": {
        "titles": ["Product Designer", "UX Designer", "UI Designer"],
        "skills": ["Figma", "User Research", "Prototyping", "Design Systems", "Wireframing"],
        "seniority": ["intern", "junior"],
        "blurb": "Own flows from research through high-fidelity prototype.",
    },
    "security": {
        "titles": ["Security Engineer", "Application Security Analyst", "SOC Analyst"],
        "skills": ["Networking", "Burp Suite", "OWASP Top 10", "Python", "SIEM", "Cryptography"],
        "seniority": ["junior", "mid"],
        "blurb": "Find and close vulnerabilities before they reach customers.",
    },
    "product": {
        "titles": ["Associate Product Manager", "Product Analyst", "Product Manager"],
        "skills": ["SQL", "Roadmapping", "User Interviews", "Analytics", "A/B Testing"],
        "seniority": ["intern", "junior"],
        "blurb": "Decide what to build next and prove it moved the number.",
    },
}

GROWTH_CLUSTERS = {"devops", "security"}

COMPANIES = [
    "Northvine", "Kettle Labs", "Pinegate", "Orbital Seven", "Larkspur",
    "Bright Anvil", "Cobalt Row", "Meridian Works", "Halcyon Systems", "Trailhead AI",
    "Quartz Analytics", "Verdant Products", "Signalfire", "Ironwood Tech", "Bluecrow",
    "Nimbus Health", "Foundry Retail", "Pathline", "Clearstack", "Aster Mobility",
]

CITIES = [
    "Bengaluru, IN", "Gurugram, IN", "Hyderabad, IN", "Pune, IN", "Mumbai, IN",
    "Noida, IN", "Chennai, IN", "Remote (IN)",
]

EMPLOYMENT = ["full_time", "full_time", "full_time", "internship", "contract"]


def _years_for(seniority: str, rng: random.Random) -> float:
    return {
        "intern": 0.0,
        "junior": float(rng.choice([0, 1])) + 0.0,
        "mid": float(rng.choice([2, 3, 4])),
        "senior": float(rng.choice([5, 6, 8])),
    }[seniority]


def generate(n: int = 2000, seed: int = 7) -> list[JobPosting]:
    rng = random.Random(seed)
    names = list(CLUSTERS)
    weights = [0.13, 0.13, 0.14, 0.11, 0.10, 0.09, 0.06, 0.06, 0.05, 0.07, 0.06]
    jobs: list[JobPosting] = []
    for i in range(n):
        cluster = rng.choices(names, weights=weights, k=1)[0]
        spec = CLUSTERS[cluster]
        title = rng.choice(spec["titles"])
        seniority = rng.choice(spec["seniority"])
        company = rng.choice(COMPANIES)
        city = rng.choice(CITIES)
        employment = "internship" if seniority == "intern" else rng.choice(EMPLOYMENT)
        pool = list(spec["skills"])
        rng.shuffle(pool)
        skills = pool[: rng.randint(3, min(7, len(pool)))]
        # A minority of postings borrow a skill from a neighbouring stack,
        # which is what makes the ranking problem non-trivial.
        if rng.random() < 0.25:
            other = rng.choice([c for c in names if c != cluster])
            skills.append(rng.choice(CLUSTERS[other]["skills"]))
        description = (
            f"{spec['blurb']} You will work with {', '.join(skills[:3])}. "
            f"{rng.choice(['A small team.', 'You report to the engineering lead.', 'Fully remote-friendly.', 'On-site preferred.'])} "
            f"Compensation {rng.randint(6, 28)} LPA."
        )
        jobs.append(
            JobPosting(
                id=f"job-{i:05d}",
                title=title,
                company=company,
                location=city,
                seniority=seniority,
                min_years=_years_for(seniority, rng),
                employment_type=employment,
                salary_lpa=float(rng.randint(6, 28)),
                skills=skills,
                description=description,
                cluster=cluster,
            )
        )
    return jobs


VIOLATION_SUFFIXES = {
    "sales": "This role also includes outbound sales targets.",
    "cold calling": "Expect cold calling prospects several hours a day.",
    "unpaid": "This position is unpaid.",
    "night shift": "Requires night shift coverage on a rotating basis.",
    "manual data entry": "Much of the day is manual data entry into spreadsheets.",
    "telecalling": "The job is primarily telecalling leads.",
}


def make_adversarial(
    jobs: list[JobPosting],
    profiles: list[dict],
    rng: random.Random,
    per_profile: int = 8,
) -> list[JobPosting]:
    """Hard negatives: for each profile, clone postings from its own target
    cluster and attach a constraint violation.

    A skill-matched posting from another cluster never reaches the retrieval
    pool, so it would test nothing. These are near-duplicates of genuinely
    relevant postings, which is the only construction where the violation
    filter is actually measured.
    """
    by_cluster: dict[str, list[JobPosting]] = {}
    for job in jobs:
        by_cluster.setdefault(job.cluster, []).append(job)

    from .ranker import skill_overlap

    out: list[JobPosting] = []
    for idx, profile in enumerate(profiles):
        constraints = [c for c in profile.get("must_avoid", []) if c in VIOLATION_SUFFIXES]
        if not constraints:
            continue
        candidate = CandidateProfile.model_validate(
            {**profile, "must_avoid": profile.get("must_avoid", [])}
        )
        cluster_jobs = by_cluster.get(profile["target_cluster"], [])
        # Clone the best-matching postings in the cluster, not arbitrary ones:
        # only those actually compete for a slot in the retrieved pool.
        ranked = sorted(
            cluster_jobs,
            key=lambda j: (skill_overlap(candidate, j)[0], j.min_years == 0),
            reverse=True,
        )
        pool = ranked[: max(per_profile * 2, 16)]
        rng.shuffle(pool)
        for n in range(per_profile):
            base = pool[n % len(pool)]
            kind = constraints[n % len(constraints)]
            out.append(
                base.model_copy(
                    update={
                        "id": f"adv-p{idx}-{kind.replace(' ', '-')}-{n:02d}",
                        "description": f"{base.description} {VIOLATION_SUFFIXES[kind]}",
                    }
                )
            )
    return out


def build_pairs(
    jobs: list[JobPosting],
    profiles: list[dict],
    rng_seed: int = 11,
    min_skill_overlap: float = 0.5,
) -> list[dict]:
    """Relevance labels.

    A posting is relevant to a profile iff all of:
      - it is in the profile's target cluster,
      - the seniority is within one step of the profile's level (and not senior),
      - at least `min_skill_overlap` of the profile's skills appear in the posting.

    The skill condition is what keeps the label set a genuine minority: without
    it, every posting in a cluster counts and precision@k is meaningless.
    """
    from .ranker import skill_overlap
    from .schemas import SENIORITY_ORDER

    pairs: list[dict] = []
    for idx, profile in enumerate(profiles):
        target = profile["target_cluster"]
        level = profile["seniority"]
        candidate = CandidateProfile.model_validate(
            {**profile, "must_avoid": profile.get("must_avoid", [])}
        )
        relevant = [
            j.id
            for j in jobs
            if j.cluster == target
            and SENIORITY_ORDER[j.seniority] - SENIORITY_ORDER[level] <= 1
            and j.seniority != "senior"
            and skill_overlap(candidate, j)[0] >= min_skill_overlap
        ]
        pairs.append(
            {
                "id": f"pair-{idx:03d}",
                "candidate": profile,
                "relevant_ids": relevant,
            }
        )
    return pairs


PROFILES = [
    {
        "id": "p0",
        "target_cluster": "llm_engineer",
        "headline": "CSE student building retrieval and LLM agents",
        "wants": "I want to build LLM-powered agents with tool use and retrieval, and evaluate output quality.",
        "skills": ["Python", "Prompt Engineering", "RAG", "Function Calling", "NumPy", "Pandas"],
        "years_experience": 0.0,
        "seniority": "intern",
        "locations_ok": ["Gurugram", "Remote"],
        "must_avoid": ["sales", "cold calling"],
    },
    {
        "id": "p1",
        "target_cluster": "ml_engineer",
        "headline": "AI/ML undergrad, computer vision projects",
        "wants": "I want applied machine learning work on real datasets, training and evaluating models.",
        "skills": ["Python", "scikit-learn", "NumPy", "Pandas", "PyTorch", "Feature Engineering"],
        "years_experience": 0.0,
        "seniority": "intern",
        "locations_ok": ["Bengaluru", "Hyderabad", "Remote"],
        "must_avoid": ["unpaid"],
    },
    {
        "id": "p2",
        "target_cluster": "backend",
        "headline": "Backend-focused CS student",
        "wants": "I want to own backend services end to end with Python and SQL.",
        "skills": ["Python", "PostgreSQL", "REST APIs", "Docker", "FastAPI"],
        "years_experience": 0.0,
        "seniority": "intern",
        "locations_ok": ["Gurugram", "Pune", "Remote"],
        "must_avoid": ["unpaid"],
    },
    {
        "id": "p3",
        "target_cluster": "data",
        "headline": "Analytics-minded CS student",
        "wants": "I want data analyst work turning messy data into dashboards and decisions.",
        "skills": ["SQL", "Python", "Pandas", "Excel", "Statistics", "Tableau"],
        "years_experience": 0.0,
        "seniority": "intern",
        "locations_ok": ["Mumbai", "Noida", "Remote"],
        "must_avoid": ["sales"],
    },
    {
        "id": "p4",
        "target_cluster": "frontend",
        "headline": "Frontend student who ships interfaces",
        "wants": "I want to build product UI in React and TypeScript.",
        "skills": ["JavaScript", "TypeScript", "React", "CSS", "Next.js"],
        "years_experience": 1.0,
        "seniority": "junior",
        "locations_ok": ["Bengaluru", "Remote"],
        "must_avoid": ["night shift"],
    },
    {
        "id": "p5",
        "target_cluster": "llm_engineer",
        "headline": "GenAI intern, one year of project work",
        "wants": "I want to build RAG pipelines and improve LLM output with evals.",
        "skills": ["Python", "LLM APIs", "RAG", "Vector Databases", "Prompt Engineering"],
        "years_experience": 1.0,
        "seniority": "junior",
        "locations_ok": ["Gurugram", "Bengaluru", "Remote"],
        "must_avoid": ["sales", "cold calling"],
    },
    {
        "id": "p6",
        "target_cluster": "qa",
        "headline": "SDET-track student",
        "wants": "I want automation testing work with Playwright and Pytest.",
        "skills": ["Python", "Pytest", "Playwright", "Selenium", "CI/CD"],
        "years_experience": 0.0,
        "seniority": "intern",
        "locations_ok": ["Chennai", "Remote"],
        "must_avoid": ["manual data entry"],
    },
    {
        "id": "p7",
        "target_cluster": "design",
        "headline": "Product design student",
        "wants": "I want UX design work from research to prototype in Figma.",
        "skills": ["Figma", "Prototyping", "User Research", "Wireframing"],
        "years_experience": 0.0,
        "seniority": "intern",
        "locations_ok": ["Mumbai", "Remote"],
        "must_avoid": ["telecalling"],
    },
    {
        "id": "p8",
        "target_cluster": "backend",
        "headline": "Platform-leaning backend student",
        "wants": "I want backend and infrastructure work with Postgres and containers.",
        "skills": ["Python", "PostgreSQL", "Docker", "REST APIs", "Linux"],
        "years_experience": 1.0,
        "seniority": "junior",
        "locations_ok": ["Pune", "Hyderabad", "Remote"],
        "must_avoid": ["unpaid"],
    },
    {
        "id": "p9",
        "target_cluster": "data",
        "headline": "Product-analytics student",
        "wants": "I want product analyst work running A/B tests and reading funnel data.",
        "skills": ["SQL", "Analytics", "A/B Testing", "Python", "Roadmapping"],
        "years_experience": 1.0,
        "seniority": "junior",
        "locations_ok": ["Bengaluru", "Gurugram", "Remote"],
        "must_avoid": ["sales"],
    },
]


def write_corpus(settings: Settings, n: int = 2000, seed: int = 7) -> dict[str, int]:
    settings.ensure_dirs()
    jobs = generate(n=n, seed=seed)

    # Hard negatives: skill-matched postings that violate a "never take" rule.
    rng = random.Random(seed + 5)
    jobs.extend(make_adversarial(jobs, PROFILES, rng, per_profile=8))

    pairs = build_pairs(jobs, PROFILES)

    with settings.jobs_path.open("w", encoding="utf-8") as fh:
        for job in jobs:
            fh.write(job.model_dump_json() + "\n")
    with settings.eval_path.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(json.dumps(pair) + "\n")

    return {"jobs": len(jobs), "pairs": len(pairs), "labelled_relevant": sum(len(p["relevant_ids"]) for p in pairs)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic job corpus and relevance labels.")
    parser.add_argument("--n", type=int, default=2000, help="number of postings to generate")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    settings = Settings()
    if args.out:
        settings = Settings(data_dir=args.out)
    stats = write_corpus(settings, n=args.n, seed=args.seed)
    print(json.dumps(stats, indent=2))
    print(f"wrote {settings.jobs_path} and {settings.eval_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
