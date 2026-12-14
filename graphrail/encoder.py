"""Sentence embeddings for triple similarity, cached per process."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

DEFAULT_ENCODER = "BAAI/bge-large-en-v1.5"


class SentenceEncoder:
    """Cached, L2-normalised sentence embeddings with cosine helpers."""

    def __init__(
        self,
        model_name: str = DEFAULT_ENCODER,
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        if device is None:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self._model = SentenceTransformer(model_name, device=device)
        self._cache: Dict[str, np.ndarray] = {}

    # -- encoding ---------------------------------------------------------
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one L2-normalised row per text, using and filling the cache."""
        texts = [str(t or "") for t in texts]
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vectors = self._model.encode(
                missing,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for text, vector in zip(missing, vectors):
                self._cache[text] = vector
        if not texts:
            return np.zeros((0, self._model.get_sentence_embedding_dimension()), dtype=np.float32)
        return np.vstack([self._cache[t] for t in texts])

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def warm(self, texts: Sequence[str]) -> None:
        """Pre-encode a batch so later single lookups are cache hits."""
        unique = [t for t in dict.fromkeys(str(t or "") for t in texts) if t not in self._cache]
        if unique:
            self.encode(unique)

    # -- similarity -------------------------------------------------------
    def cosine(self, a: str, b: str) -> float:
        """Cosine similarity of two strings; vectors are already normalised.

        Strings that are equal after lowercasing and whitespace collapsing
        score 1 outright, so a literal match never depends on the encoder.
        """
        if not a or not b:
            return float("nan")
        if " ".join(str(a).lower().split()) == " ".join(str(b).lower().split()):
            return 1.0
        va, vb = self.encode([a, b])
        return float(np.dot(va, vb))

    def cosine_to_many(self, query: str, candidates: Sequence[str]) -> np.ndarray:
        if not candidates:
            return np.zeros(0, dtype=np.float32)
        vectors = self.encode([query, *candidates])
        return vectors[1:] @ vectors[0]

    def clear_cache(self) -> None:
        self._cache.clear()
