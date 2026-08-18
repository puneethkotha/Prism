"""Query encoder shared by the harness. Same model as the corpus (all-MiniLM-L6-v2,
384-d, L2-normalized), so query and document vectors live in the same space.
"""
from __future__ import annotations

import numpy as np

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


def encode(query: str) -> np.ndarray:
    v = _model().encode(query, normalize_embeddings=True)
    return np.asarray(v, dtype=np.float32)


def encode_batch(queries: list[str]) -> np.ndarray:
    v = _model().encode(queries, normalize_embeddings=True, batch_size=64)
    return np.asarray(v, dtype=np.float32)
