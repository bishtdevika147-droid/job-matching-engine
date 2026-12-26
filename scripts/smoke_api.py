import json
import urllib.request

BASE = "http://127.0.0.1:8123"


def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.status, json.loads(resp.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as resp:
        return resp.status, json.loads(resp.read())


status, health = get("/health")
print("health", status, health)

status, body = post(
    "/match",
    {
        "candidate": {
            "headline": "CSE student",
            "wants": "LLM agents with retrieval and evals",
            "skills": ["Python", "RAG", "Prompt Engineering"],
            "seniority": "intern",
            "locations_ok": ["Gurugram", "Remote"],
            "must_avoid": ["sales"],
        },
        "top_k": 3,
        "use_llm": False,
    },
)
print("match", status, "results:", len(body["results"]))
for r in body["results"]:
    print("  ", r["title"], "|", r["score"], "|", r["reason"][:70])

status, job = get("/jobs/" + body["results"][0]["id"])
print("job lookup", status, job["title"])

try:
    get("/jobs/does-not-exist")
except urllib.error.HTTPError as e:
    print("404 path ok:", e.code)
