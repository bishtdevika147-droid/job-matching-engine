from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from .schemas import JobPosting


class SQLiteVectorStore:
    """Brute-force cosine search over float32 blobs in SQLite.

    Exact search, no index. At 2k postings this is sub-millisecond; the pgvector
    backend in PgVectorStore is the one that scales past ~1M rows.
    """

    def __init__(self, path: Path, dim: int) -> None:
        self.path = Path(path)
        self.dim = dim
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._matrix: np.ndarray | None = None
        self._ids: list[str] | None = None
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS jobs ("
            "  row INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  id TEXT UNIQUE NOT NULL,"
            "  doc TEXT NOT NULL,"
            "  emb BLOB NOT NULL,"
            "  dim INTEGER NOT NULL)"
        )
        self._conn.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self._conn.commit()

    # -- writes -----------------------------------------------------------
    def reset(self) -> None:
        self._conn.execute("DELETE FROM jobs")
        self._conn.execute("DELETE FROM meta")
        self._conn.commit()
        self._invalidate()

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute("INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)", (key, value))
        self._conn.commit()

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT v FROM meta WHERE k = ?", (key,)).fetchone()
        return row[0] if row else None

    def add(self, jobs: list[JobPosting], embeddings: np.ndarray) -> None:
        if len(jobs) != len(embeddings):
            raise ValueError(f"got {len(jobs)} jobs but {len(embeddings)} embeddings")
        rows = [
            (job.id, job.model_dump_json(), emb.astype(np.float32).tobytes(), int(emb.shape[0]))
            for job, emb in zip(jobs, embeddings)
        ]
        self._conn.executemany(
            "INSERT OR REPLACE INTO jobs (id, doc, emb, dim) VALUES (?, ?, ?, ?)", rows
        )
        self._conn.commit()
        self._invalidate()

    # -- reads ------------------------------------------------------------
    def _invalidate(self) -> None:
        self._matrix = None
        self._ids = None

    def _load(self) -> None:
        if self._matrix is not None:
            return
        rows = self._conn.execute("SELECT id, emb, dim FROM jobs ORDER BY row").fetchall()
        if not rows:
            self._matrix = np.zeros((0, self.dim), dtype=np.float32)
            self._ids = []
            return
        dim = rows[0][2]
        self._ids = [r[0] for r in rows]
        self._matrix = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows]).astype(np.float32)
        if dim != self.dim:
            raise ValueError(f"store dim {dim} != configured dim {self.dim}")

    def __len__(self) -> int:
        self._load()
        assert self._ids is not None
        return len(self._ids)

    def jobs(self) -> list[JobPosting]:
        docs = self._conn.execute("SELECT doc FROM jobs ORDER BY row").fetchall()
        return [JobPosting.model_validate_json(d[0]) for d in docs]

    def get(self, job_id: str) -> JobPosting | None:
        row = self._conn.execute("SELECT doc FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return JobPosting.model_validate_json(row[0]) if row else None

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        self._load()
        assert self._matrix is not None and self._ids is not None
        if len(self._ids) == 0:
            return []
        scores = self._matrix @ query.astype(np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self._ids[i], float(scores[i])) for i in top]

    def close(self) -> None:
        self._conn.close()


class PgVectorStore:
    """pgvector backend for production scale.

    Requires: `pip install "psycopg[binary]"` and a Postgres instance with the
    vector extension. Schema lives in src/jobmatch/schema.sql.
    """

    def __init__(self, dsn: str, dim: int) -> None:
        try:
            import psycopg  # noqa: F401
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError('psycopg is not installed. Run `pip install "psycopg[binary]"`.') from exc
        import psycopg

        self.dim = dim
        self._conn = psycopg.connect(dsn, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")

    def reset(self) -> None:
        self._conn.execute("DROP TABLE IF EXISTS jobs")
        self._apply_schema()

    def _apply_schema(self) -> None:
        schema_path = Path(__file__).with_name("schema.sql")
        self._conn.execute(schema_path.read_text(encoding="utf-8").replace("{dim}", str(self.dim)))

    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (k, v) VALUES (%s, %s) ON CONFLICT (k) DO UPDATE SET v = EXCLUDED.v",
            (key, value),
        )

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT v FROM meta WHERE k = %s", (key,)).fetchone()
        return row[0] if row else None

    def add(self, jobs: list[JobPosting], embeddings: np.ndarray) -> None:
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO jobs (id, doc, embedding) VALUES (%s, %s, %s::vector) "
                "ON CONFLICT (id) DO UPDATE SET doc = EXCLUDED.doc, embedding = EXCLUDED.embedding",
                [(j.id, j.model_dump_json(), _vector_literal(e)) for j, e in zip(jobs, embeddings)],
            )

    def __len__(self) -> int:
        return int(self._conn.execute("SELECT count(*) FROM jobs").fetchone()[0])

    def jobs(self) -> list[JobPosting]:
        rows = self._conn.execute("SELECT doc FROM jobs ORDER BY id").fetchall()
        return [JobPosting.model_validate_json(r[0]) for r in rows]

    def get(self, job_id: str) -> JobPosting | None:
        row = self._conn.execute("SELECT doc FROM jobs WHERE id = %s", (job_id,)).fetchone()
        return JobPosting.model_validate_json(row[0]) if row else None

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        rows = self._conn.execute(
            "SELECT id, 1 - (embedding <=> %s::vector) AS score "
            "FROM jobs ORDER BY embedding <=> %s::vector LIMIT %s",
            (_vector_literal(query), _vector_literal(query), k),
        ).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    def close(self) -> None:
        self._conn.close()


def _vector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def connect(settings) -> SQLiteVectorStore | PgVectorStore:
    """Pick the store backend. Set JOBMATCH_PG_DSN to use pgvector."""
    import os

    dsn = os.getenv("JOBMATCH_PG_DSN")
    if dsn:
        return PgVectorStore(dsn, settings.embed_dim)
    return SQLiteVectorStore(settings.db_path, settings.embed_dim)
