from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import Settings
from .pipeline import build_index, explain_group, load_context, match
from .schemas import CandidateProfile


def _cmd_index(settings: Settings, args: argparse.Namespace) -> int:
    stats = build_index(settings)
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_match(settings: Settings, args: argparse.Namespace) -> int:
    candidate = _load_candidate(args)
    ctx = load_context(settings)
    results, usage = match(ctx, candidate, top_k=args.top_k, use_llm=not args.no_llm)
    ctx.store.close()

    if results:
        print(
            f"{len(results)} matches for: {candidate.wants or candidate.headline or 'candidate'}\n"
        )
        print(explain_group(results, limit=len(results)))
    else:
        print("no matches; try loosening must_avoid or locations_ok")

    if not args.quiet:
        print(f"\ntokens: input={usage['input_tokens']} output={usage['output_tokens']} requests={usage['requests']}")
    if args.json:
        print(json.dumps([r.model_dump() for r in results], indent=2))
    return 0


def _load_candidate(args: argparse.Namespace) -> CandidateProfile:
    if args.resume:
        from pathlib import Path

        raw = Path(args.resume).read_text(encoding="utf-8")
        data = json.loads(raw) if raw.lstrip().startswith("{") else _profile_from_resume_text(raw)
        return CandidateProfile.model_validate(data)
    if not (args.wants or args.headline):
        raise SystemExit("provide --wants and/or --headline, or --resume <file>")
    skills = [s.strip() for s in (args.skills or "").split(",") if s.strip()]
    locations = [s.strip() for s in (args.locations or "").split(",") if s.strip()]
    avoid = [s.strip() for s in (args.avoid or "").split(",") if s.strip()]
    return CandidateProfile(
        headline=args.headline or "",
        wants=args.wants or "",
        skills=skills,
        years_experience=args.years,
        seniority=args.seniority,
        locations_ok=locations,
        must_avoid=avoid,
    )


def _profile_from_resume_text(text: str) -> dict:
    """Minimal heuristic extractor over pasted resume text.

    Recognises a `Skills:` line and a `Wants:` line. For anything structured,
    use the committed JSON profile instead; this is the quick path.
    """
    wants, skills, headline = "", [], ""
    for line in text.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if low.startswith("wants:"):
            wants = stripped.split(":", 1)[1].strip()
        elif low.startswith("skills:"):
            skills = [s.strip() for s in stripped.split(":", 1)[1].split(",") if s.strip()]
        elif low.startswith("headline:"):
            headline = stripped.split(":", 1)[1].strip()
    if not headline:
        headline = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return {
        "headline": headline,
        "wants": wants,
        "skills": skills,
        "years_experience": 0.0,
        "seniority": "intern",
        "locations_ok": [],
        "must_avoid": [],
    }


def _cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    from pathlib import Path

    from .schemas import JobPosting

    src = Path(args.file)
    if not src.exists():
        raise SystemExit(f"no such file: {src}")
    settings.ensure_dirs()
    count = 0
    with settings.jobs_path.open("a", encoding="utf-8") as out:
        for line in src.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            job = JobPosting.model_validate_json(line)
            out.write(job.model_dump_json() + "\n")
            count += 1
    print(f"appended {count} postings to {settings.jobs_path}; re-run `index` to embed them")
    return 0


def _cmd_serve(settings: Settings, args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("jobmatch.api:app", host=args.host, port=args.port, reload=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobmatch", description="Semantic job matching with LLM re-ranking.")
    parser.add_argument("--data-dir", default=None, help="override data directory")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="embed jobs.jsonl into the vector store")
    p_index.set_defaults(func=_cmd_index)

    p_match = sub.add_parser("match", help="rank postings for a candidate")
    p_match.add_argument("--wants", help="what the candidate wants, in their words")
    p_match.add_argument("--headline")
    p_match.add_argument("--skills", help="comma-separated")
    p_match.add_argument("--locations", help="comma-separated")
    p_match.add_argument("--avoid", help="comma-separated hard 'never take' constraints")
    p_match.add_argument("--years", type=float, default=0.0)
    p_match.add_argument("--seniority", default="intern", choices=["intern", "junior", "mid", "senior"])
    p_match.add_argument("--resume", help="path to a resume text file or a profile JSON")
    p_match.add_argument("--top-k", type=int, default=10)
    p_match.add_argument("--no-llm", action="store_true", help="use deterministic re-ranking only")
    p_match.add_argument("--json", action="store_true")
    p_match.add_argument("--quiet", action="store_true")
    p_match.set_defaults(func=_cmd_match)

    p_ingest = sub.add_parser("ingest", help="append postings from a JSONL file")
    p_ingest.add_argument("file")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_serve = sub.add_parser("serve", help="run the HTTP API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=_cmd_serve)

    p_eval = sub.add_parser("eval", help="run the offline eval harness")
    p_eval.add_argument("--k", type=int, default=10)
    p_eval.add_argument("--pool", type=int, default=None)
    p_eval.add_argument("--json-out", default=None)
    p_eval.set_defaults(func=lambda s, a: __import__("jobmatch.eval", fromlist=["main"]).main(
        ["--k", str(a.k)] + (["--pool", str(a.pool)] if a.pool else [])
        + (["--json-out", a.json_out] if a.json_out else [])
    ))

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    settings = Settings()
    if args.data_dir:
        settings = Settings(data_dir=__import__("pathlib").Path(args.data_dir))
    return int(args.func(settings, args) or 0)


if __name__ == "__main__":
    sys.exit(main())
