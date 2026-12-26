# jobmatch

Semantic job matching: dense retrieval over postings, a structured re-ranking
stage with hard-constraint filtering, and an LLM stage that writes the
one-sentence "why this match". Includes an offline eval harness with ablations.

Built to mirror how Elip (YC W25) describes its core loop: understand what a
person wants, find the roles that fit among millions of postings, say why.

## Results (measured, not estimated)

`python -m jobmatch eval --k 10` over 2,080 synthetic postings and 10 labelled
candidate profiles, 50-candidate retrieval pool:

| Configuration | precision@10 | recall@10 | MRR | constraint leakage in top-10 |
|---|---|---|---|---|
| dense retrieval only | 0.82 | 0.045 | 0.90 | **3.0%** |
| + hard-constraint filter | 0.82 | 0.045 | 0.90 | **0.0%** |
| + skill overlap | 0.83 | 0.046 | 0.85 | 0.0% |
| + full hybrid (shipped) | **0.90** | **0.049** | 0.90 | 0.0% |

**precision@10 +9.8% over the dense baseline at 2,000 postings**, and the
constraint filter takes "never take" violations in the top 10 from 3% to 0%.

Reproduce with `python -m jobmatch eval --k 10 --json-out reports/eval.json`.
Full report: [`reports/eval.json`](reports/eval.json).

The lift is corpus-size dependent, which is expected: at 300 postings the pool
is nearly the whole corpus and the same ablations give **+12.7%** (0.79 → 0.89).
Quote the corpus size alongside the number.

Notes on honesty of the numbers:
- The corpus is synthetic (`data_gen.py`), so absolute values are not
  production numbers. Relative deltas between ablations are the real result.
- The adversarial set is built deliberately: postings are cloned from the
  *best-matching* postings in each profile's cluster and then given a
  constraint violation. Cloning weak postings produced a trivially perfect
  0% leakage because they never entered the retrieval pool. That version of
  the benchmark was discarded.
- recall@10 is low by construction: ~180 postings are labelled relevant per
  profile, so a top-10 list cannot recall much. Precision and MRR are the
  informative metrics here.

## Architecture

```
candidate query
      |
      v
[TfidfSvdEmbedder | SentenceTransformer]  --->  dense vector
      |
      v
[SQLite exact search | pgvector HNSW]     --->  top-50 candidates
      |
      v
structured re-ranker:
    skill overlap (3.4) + location (1.6) + seniority (1.5)
    + years (1.0) + text affinity (0.8)
    - hard "never take" violations (filtered, not just penalised)
      |
      v
[Claude tool-use re-ranker]  structured JSON, schema-validated, retried
      |
      v
top-k matches, each with a one-sentence reason
```

Two backends, chosen by environment variable, no code change:

| Concern | Default (offline) | Production |
|---|---|---|
| Embeddings | `tfidf-svd` (sklearn, no download) | `sentence-transformers` |
| Vector store | SQLite, brute-force cosine | Postgres + pgvector HNSW |

The `AnthropicReranker` calls the Messages API with a forced tool
(`submit_ranking`), validates the response against a Pydantic schema, checks
that the returned id set exactly matches the input id set, and retries with a
corrective nudge. After the retry budget it returns the deterministic ranking,
so a bad model response degrades quality but never empties the result set.
That path is covered by tests using `httpx.MockTransport`.

## Quickstart

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -e ".[dev]"

python -m jobmatch.data_gen --n 2000     # synthetic corpus + labels
python -m jobmatch index                 # embed into the vector store
python -m jobmatch match --resume profiles/devika.json --top-k 5

python -m jobmatch eval --k 10           # ablations
python -m jobmatch serve                 # FastAPI on :8000
python -m pytest                         # 32 tests
```

With an LLM:
```bash
export ANTHROPIC_API_KEY=sk-...
python -m jobmatch match --resume profiles/devika.json   # reasons written by Claude
```

Neural embeddings:
```bash
pip install -e ".[neural]"
export JOBMATCH_EMBEDDER=sentence-transformers
python -m jobmatch index
```

pgvector:
```bash
pip install -e ".[postgres]"
docker compose up -d postgres
export JOBMATCH_PG_DSN=postgresql://jobmatch:jobmatch@localhost:5432/jobmatch
python -m jobmatch index
```

Docker (API + pgvector together):
```bash
docker compose up --build      # http://localhost:8000/docs
```

## API

```
GET  /health
POST /match          {candidate, top_k, use_llm} -> {results, usage}
GET  /jobs/{id}
```

## Layout

```
src/jobmatch/
  embeddings.py   tfidf->SVD embedder, optional sentence-transformers
  store.py        SQLite brute-force + pgvector HNSW backends
  ranker.py       hybrid scoring, constraint filtering, reason generation
  llm.py          Claude tool-use re-ranking with validation and retry
  eval.py         precision/recall/MRR ablations
  data_gen.py     synthetic corpus + hard-negative construction
  api.py          FastAPI service
  cli.py          index | match | eval | ingest | serve
tests/            32 tests incl. mocked LLM failure paths
```

## What I would do next

1. Replace the synthetic corpus with a real scraped snapshot and re-run the
   ablations; the weights were tuned on synthetic data and will need refitting.
2. Swap the two-stage ranker for a learned-to-rank model (LightGBM on the
   same signals) and compare against the hand-tuned weights.
3. Add an LLM-as-judge eval alongside the labelled set, and measure agreement
   between the judge and the labels before trusting it.
