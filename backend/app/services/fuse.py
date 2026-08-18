"""Reciprocal Rank Fusion for the server retriever.

Mirrors eval/ir/rrf.py and frontend/src/engine/rrf.ts. Rank-only, k=60.

    score(d) = sum_i 1 / (k + rank_i(d))
"""
from __future__ import annotations

from collections import defaultdict

RRF_K = 60


def rrf_fuse(ranked_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
