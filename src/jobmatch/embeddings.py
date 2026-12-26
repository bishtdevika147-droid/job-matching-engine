from __future__ import annotations

import numpy as np


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    return (matrix / norm).astype(np.float32)


class TfidfSvdEmbedder:
    """Dependency-light dense embedder: TF-IDF (1-2 grams) -> TruncatedSVD -> L2.

    This is the default backend so the project runs offline with no model download.
    Set JOBMATCH_EMBEDDER=sentence-transformers for the neural backend.
    """

    name = "tfidf-svd"

    def __init__(self, dim: int = 128, seed: int = 0) -> None:
        self.dim = dim
        self.seed = seed
        self._vectorizer = None
        self._svd = None
        self._fitted_dim = 0

    def fit(self, docs: list[str]) -> "TfidfSvdEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not docs:
            raise ValueError("cannot fit embedder on an empty corpus")

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            stop_words="english",
            lowercase=True,
        )
        tfidf = self._vectorizer.fit_transform(docs)

        k = max(2, min(self.dim, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self._svd.fit(tfidf)
        self._fitted_dim = k
        return self

    def encode(self, docs: list[str]) -> np.ndarray:
        if self._vectorizer is None or self._svd is None:
            raise RuntimeError("embedder must be fitted before encode()")
        if not docs:
            return np.zeros((0, self._fitted_dim), dtype=np.float32)
        return l2_normalize(self._svd.transform(self._vectorizer.transform(docs)))

    @property
    def signature(self) -> str:
        return f"{self.name}:dim={self._fitted_dim or self.dim}"


class SentenceTransformerEmbedder:
    """Optional neural backend. Requires `pip install sentence-transformers`."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._fitted_dim = 0

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ImportError(
                    "sentence-transformers is not installed. "
                    "Run `pip install sentence-transformers` or set JOBMATCH_EMBEDDER=tfidf."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
            self._fitted_dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    def fit(self, docs: list[str]) -> "SentenceTransformerEmbedder":
        self._load()
        return self

    def encode(self, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.zeros((0, self._fitted_dim or 384), dtype=np.float32)
        vectors = self._load().encode(docs, convert_to_numpy=True, show_progress_bar=False)
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    @property
    def signature(self) -> str:
        return f"{self.name}:{self.model_name}"


def get_embedder(backend: str, dim: int) -> TfidfSvdEmbedder | SentenceTransformerEmbedder:
    if backend == "tfidf":
        return TfidfSvdEmbedder(dim=dim)
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder backend: {backend!r} (expected 'tfidf' or 'sentence-transformers')")
