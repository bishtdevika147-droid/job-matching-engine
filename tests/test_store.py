from __future__ import annotations

import json

import numpy as np
import pytest

from jobmatch.config import Settings
from jobmatch.store import SQLiteVectorStore, _vector_literal


def make_store(tmp_path, dim=4) -> SQLiteVectorStore:
    return SQLiteVectorStore(tmp_path / "t.sqlite3", dim=dim)


def test_store_roundtrip_and_len(tmp_path):
    from jobmatch.schemas import JobPosting

    store = make_store(tmp_path)
    jobs = [
        JobPosting(
            id="a", title="A", company="X", location="Y", seniority="intern",
            skills=["Python"], description="d",
        )
    ]
    store.add(jobs, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    assert len(store) == 1
    assert store.get("a").title == "A"
    assert store.get("missing") is None
    assert len(store.jobs()) == 1
    store.close()


def test_search_returns_best_first(tmp_path):
    from jobmatch.schemas import JobPosting

    store = make_store(tmp_path)
    jobs = [
        JobPosting(id=str(i), title="t", company="c", location="l", seniority="intern",
                   skills=[], description="d")
        for i in range(3)
    ]
    vectors = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32
    )
    store.add(jobs, vectors)
    hits = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), k=2)
    assert len(hits) == 2
    assert hits[0][0] == "0"
    assert hits[0][1] == pytest.approx(1.0)
    assert hits[1][1] <= hits[0][1]
    store.close()


def test_search_on_empty_store_returns_nothing(tmp_path):
    store = make_store(tmp_path)
    assert store.search(np.zeros(4, dtype=np.float32), k=5) == []
    assert len(store) == 0
    store.close()


def test_meta_roundtrip_and_reset(tmp_path):
    store = make_store(tmp_path)
    store.set_meta("embedder", "tfidf-svd:dim=4")
    assert store.get_meta("embedder") == "tfidf-svd:dim=4"
    assert store.get_meta("nope") is None
    store.reset()
    assert store.get_meta("embedder") is None
    store.close()


def test_add_rejects_shape_mismatch(tmp_path):
    store = make_store(tmp_path)
    from jobmatch.schemas import JobPosting

    job = JobPosting(id="a", title="t", company="c", location="l", seniority="intern",
                     skills=[], description="d")
    with pytest.raises(ValueError):
        store.add([job], np.zeros((2, 4), dtype=np.float32))
    store.close()


def test_pgvector_literal_format():
    assert _vector_literal(np.array([1.5, -2.0], dtype=np.float32)) == "[1.500000,-2.000000]"


def test_settings_paths_derive_from_data_dir(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert s.jobs_path == tmp_path / "jobs.jsonl"
    assert s.eval_path == tmp_path / "eval_pairs.jsonl"
    s.ensure_dirs()
    assert tmp_path.exists()
