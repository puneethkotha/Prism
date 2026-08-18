"""Retrieval stages for the harness, on the exact same algorithms the on-device
build uses. Dense scoring is exact (numpy) so first-stage recall is not confounded
by ANN approximation; the server reference uses pgvector's ANN index.

Stages:
  dense_exact  : cosine kNN over float32 embeddings.
  bm25         : Okapi BM25 (eval/ir/bm25.py).
  hybrid (rrf) : RRF fuse of dense + bm25 rank lists (k=60).
  rerank       : cross-encoder over the fused top-N.

Quantization variants for the compression curve:
  float16 (halfvec), int8 (scalar), binary (1-bit + Hamming), and
  binary + asymmetric float rescore, binary + cross-encoder rerank.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ir.rrf import rrf_fuse  # noqa: E402

CAND = 100  # per-leg candidate depth
FUSE_N = 50  # fused shortlist size for reranking


# ---------- dense (float32, exact) ----------
def dense_scores(corpus, qvec: np.ndarray) -> np.ndarray:
    return corpus.emb @ qvec  # both L2-normalized -> cosine


def topk_from_scores(scores: np.ndarray, k: int) -> list[int]:
    if k >= len(scores):
        idx = np.argsort(-scores)
    else:
        part = np.argpartition(-scores, k)[:k]
        idx = part[np.argsort(-scores[part])]
    return idx.tolist()


def dense_rank(corpus, qvec, k=CAND) -> list[int]:
    return topk_from_scores(dense_scores(corpus, qvec), k)


# ---------- bm25 ----------
def bm25_rank(corpus, query: str, k=CAND) -> list[int]:
    return [idx for idx, _ in corpus.bm25.top_k(query, k)]


# ---------- rrf ----------
def hybrid_rank(corpus, qvec, query: str, k=CAND) -> list[int]:
    d = dense_rank(corpus, qvec, k)
    b = bm25_rank(corpus, query, k)
    return [idx for idx, _ in rrf_fuse([d, b])]


# ---------- rerank ----------
def rerank(corpus, cross_encoder, query: str, candidate_idx: list[int], top_k: int) -> list[int]:
    shortlist = candidate_idx[:FUSE_N]
    pairs = [[query, corpus.text(i)] for i in shortlist]
    scores = cross_encoder.predict(pairs, convert_to_numpy=True, show_progress_bar=False)
    order = np.argsort(-scores)
    return [shortlist[i] for i in order][:top_k]


# ---------- quantization ----------
def binarize(emb: np.ndarray) -> np.ndarray:
    """1 bit per dim, threshold at 0 (matches pgvector binary_quantize)."""
    return np.packbits((emb > 0).astype(np.uint8), axis=1)


def hamming_scores(bin_docs: np.ndarray, bin_q: np.ndarray) -> np.ndarray:
    """Return -Hamming distance (so higher = closer), via XOR + popcount."""
    xor = np.bitwise_xor(bin_docs, bin_q)
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    dist = lut[xor].sum(axis=1)
    return -dist.astype(np.float32)


def int8_quantize(emb: np.ndarray):
    """Per-dimension symmetric int8 scalar quantization."""
    scale = np.abs(emb).max(axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    q = np.clip(np.round(emb / scale * 127), -127, 127).astype(np.int8)
    return q, scale


def float16_scores(emb16: np.ndarray, q16: np.ndarray) -> np.ndarray:
    return (emb16.astype(np.float32) @ q16.astype(np.float32))
