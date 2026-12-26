from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default


@dataclass(frozen=True)
class Settings:
    """Runtime configuration. Everything is overridable by environment variable."""

    data_dir: Path = field(default_factory=lambda: Path(_env("JOBMATCH_DATA", str(PROJECT_ROOT / "data"))))
    embedder: str = field(default_factory=lambda: _env("JOBMATCH_EMBEDDER", "tfidf"))
    embed_dim: int = field(default_factory=lambda: int(_env("JOBMATCH_DIM", "128")))

    top_k: int = 10
    rerank_pool: int = 50

    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY") or None)
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-sonnet-4-5"))

    @property
    def jobs_path(self) -> Path:
        return self.data_dir / "jobs.jsonl"

    @property
    def eval_path(self) -> Path:
        return self.data_dir / "eval_pairs.jsonl"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobmatch.sqlite3"

    @property
    def embedder_path(self) -> Path:
        return self.data_dir / "embedder.joblib"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
