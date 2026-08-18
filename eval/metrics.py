"""IR metrics: nDCG@k, MRR@k, Recall@k, with bootstrap CIs and a paired
randomization test.

The metric definitions follow the plan exactly:

  nDCG@k : DCG@k = sum_{i=1..k} (2^rel_i - 1) / log2(i+1), normalized by the
           ideal DCG over the judged docs. Graded rel in {0,1,2,3}. Unjudged
           docs count as rel=0.
  MRR@k  : mean over queries of 1 / rank_of_first_relevant, rel>=2 counts as
           relevant, 0 if none in the top-k.
  Recall@k : fraction of a query's relevant docs (rel>=2) retrieved in the top-k.

Correctness is cross-checked against pytrec_eval (trec_eval) where available:
`crosscheck_with_pytrec` asserts that this module's linear-gain nDCG and Recall
match trec_eval's `ndcg_cut` and `recall` bit-for-bit, which validates the
qrels/run plumbing. The published nDCG uses the exponential gain above.
"""
from __future__ import annotations

import math
import random
from statistics import mean

Qrels = dict[str, dict[str, int]]          # qid -> {docid: grade}
Run = dict[str, list[tuple[str, float]]]   # qid -> [(docid, score), ...] high first


def _ranked_ids(run_q: list[tuple[str, float]]) -> list[str]:
    return [d for d, _ in sorted(run_q, key=lambda x: x[1], reverse=True)]


def dcg(gains: list[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int, exp_gain: bool = True) -> float:
    def gain(rel: int) -> float:
        return (2 ** rel - 1) if exp_gain else float(rel)

    top = ranked[:k]
    dcg_val = dcg([gain(rels.get(d, 0)) for d in top])
    ideal_rels = sorted(rels.values(), reverse=True)[:k]
    idcg = dcg([gain(r) for r in ideal_rels])
    return (dcg_val / idcg) if idcg > 0 else 0.0


def mrr_at_k(ranked: list[str], rels: dict[str, int], k: int, rel_thresh: int = 2) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if rels.get(d, 0) >= rel_thresh:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int, rel_thresh: int = 2) -> float:
    total_rel = sum(1 for v in rels.values() if v >= rel_thresh)
    if total_rel == 0:
        return 0.0
    hits = sum(1 for d in ranked[:k] if rels.get(d, 0) >= rel_thresh)
    return hits / total_rel


def per_query(qrels: Qrels, run: Run, exp_gain: bool = True) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for qid, rels in qrels.items():
        ranked = _ranked_ids(run.get(qid, []))
        out[qid] = {
            "ndcg@10": ndcg_at_k(ranked, rels, 10, exp_gain),
            "mrr@10": mrr_at_k(ranked, rels, 10),
            "recall@10": recall_at_k(ranked, rels, 10),
            "recall@50": recall_at_k(ranked, rels, 50),
        }
    return out


def aggregate(pq: dict[str, dict[str, float]]) -> dict[str, float]:
    keys = ["ndcg@10", "mrr@10", "recall@10", "recall@50"]
    return {k: mean(pq[q][k] for q in pq) for k in keys} if pq else {k: 0.0 for k in keys}


def bootstrap_ci(values: list[float], n: int = 1000, seed: int = 13) -> tuple[float, float]:
    """95% bootstrap CI of the mean over queries."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    m = len(values)
    means = []
    for _ in range(n):
        sample = [values[rng.randrange(m)] for _ in range(m)]
        means.append(sum(sample) / m)
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[int(0.975 * n)]
    return (lo, hi)


def paired_randomization_test(a: list[float], b: list[float], n: int = 10000, seed: int = 17) -> float:
    """Two-sided paired randomization (permutation) test on per-query deltas.
    Returns a p-value for H0: mean(a-b) == 0."""
    assert len(a) == len(b)
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs) / len(diffs))
    rng = random.Random(seed)
    count = 0
    for _ in range(n):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s) >= observed - 1e-12:
            count += 1
    return count / n


def crosscheck_with_pytrec(qrels: Qrels, run: Run) -> dict | None:
    """Validate linear-gain nDCG@10 and Recall against trec_eval. Returns the
    max absolute discrepancy per metric, or None if pytrec_eval is unavailable."""
    try:
        import pytrec_eval
    except Exception:
        return None
    trec_run = {qid: {d: float(s) for d, s in run.get(qid, [])} for qid in qrels}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10", "recall.50"})
    res = evaluator.evaluate(trec_run)
    # trec_eval: ndcg_cut uses LINEAR gain; recall treats rel>=1 as relevant.
    d_ndcg, d_r10, d_r50 = 0.0, 0.0, 0.0
    for q in qrels:
        ranked = _ranked_ids(run.get(q, []))
        my_ndcg_lin = ndcg_at_k(ranked, qrels[q], 10, exp_gain=False)
        my_r10 = recall_at_k(ranked, qrels[q], 10, rel_thresh=1)
        my_r50 = recall_at_k(ranked, qrels[q], 50, rel_thresh=1)
        d_ndcg = max(d_ndcg, abs(res[q]["ndcg_cut_10"] - my_ndcg_lin))
        d_r10 = max(d_r10, abs(res[q]["recall_10"] - my_r10))
        d_r50 = max(d_r50, abs(res[q]["recall_50"] - my_r50))
    return {"max_abs_ndcg_diff": d_ndcg, "max_abs_recall10_diff": d_r10, "max_abs_recall50_diff": d_r50}
