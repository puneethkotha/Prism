"""Reciprocal Rank Fusion (rank-only), the paper default k=60.

    score(d) = sum_i 1 / (k + rank_i(d))

where rank_i(d) is the 1-based rank of doc d in ranked list i. Docs missing
from a list contribute nothing from that list. Scores from the input systems
are discarded (rank-only), so there is no per-corpus normalization to tune.
"""
from __future__ import annotations

from collections import defaultdict


def rrf_fuse(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Fuse several ranked lists of doc ids into one, high score first."""
    scores: dict[int, float] = defaultdict(float)
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
