"""Cross-encoder reranking (second stage).

Default / portable model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M, Apache-2.0)
-- the same model reused in the browser build, which keeps server and client
rankings comparable. Server ceiling: BAAI/bge-reranker-v2-m3 (568M, Apache-2.0),
selectable via PRISM_RERANKER.

Both are Apache-2.0. jina-reranker-v2 is deliberately excluded: its weights are
CC-BY-NC-4.0 (non-commercial), which disqualifies it from a portfolio meant to
double as commercially usable.
"""
from __future__ import annotations

import os

_MODELS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge": "BAAI/bge-reranker-v2-m3",
}


class Reranker:
    def __init__(self, model_key: str | None = None):
        self.model_key = model_key or os.getenv("PRISM_RERANKER", "minilm")
        self.model_name = _MODELS.get(self.model_key, self.model_key)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, docs: list[tuple[int, str]], top_k: int) -> list[tuple[int, float]]:
        """docs: list of (doc_id, text). Returns (doc_id, ce_score) sorted desc."""
        if not docs:
            return []
        pairs = [[query, d[1]] for d in docs]
        scores = self.model.predict(pairs, convert_to_numpy=True, show_progress_bar=False)
        ranked = sorted(
            ((docs[i][0], float(scores[i])) for i in range(len(docs))),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]


reranker = Reranker()
