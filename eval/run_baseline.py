"""Phase-0 deliverable: reproduce the honest dense-only baseline.

Loads the corpus, cached query embeddings and qrels, runs dense-only exact
cosine kNN, computes nDCG@10 / MRR@10 / Recall@10 / Recall@50, writes
eval/results/dense_only.json, and verifies reproducibility to +/- 0.001 against
any previously published value.

    python eval/run_baseline.py
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from corpus import Corpus, CACHE  # noqa: E402
import pipeline as P  # noqa: E402
import metrics as M  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


def main():
    corpus = Corpus()
    qids = json.loads((CACHE / "qids.json").read_text())
    qembs = np.load(CACHE / "qemb.npy")

    qrels: M.Qrels = {}
    for line in (HERE / "qrels.txt").read_text().splitlines():
        if line.strip():
            qid, _z, docid, grade = line.split()
            qrels.setdefault(qid, {})[docid] = int(grade)

    keys = [q for q in qids if any(g >= 2 for g in qrels.get(q, {}).values())]

    run: M.Run = {}
    for qid, qv in zip(qids, qembs):
        scores = P.dense_scores(corpus, qv)
        idx = P.topk_from_scores(scores, 100)
        run[qid] = [(str(corpus.ids[i]), float(scores[i])) for i in idx]

    qrels_eval = {q: qrels[q] for q in keys}
    pq = M.per_query(qrels_eval, run)
    agg = M.aggregate(pq)
    ndcgs = [pq[q]["ndcg@10"] for q in keys]
    lo, hi = M.bootstrap_ci(ndcgs)

    prev = None
    out_path = RESULTS / "dense_only.json"
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())["mean"]["ndcg@10"]
        except Exception:
            prev = None

    obj = {
        "stage": "dense_only",
        "n_queries": len(keys),
        "mean": {k: round(v, 4) for k, v in agg.items()},
        "ndcg@10_ci95": [round(lo, 4), round(hi, 4)],
        "per_query": {q: {k: round(v, 4) for k, v in pq[q].items()} for q in keys},
    }
    out_path.write_text(json.dumps(obj, indent=2))

    print(f"dense-only nDCG@10 = {agg['ndcg@10']:.4f}  "
          f"MRR@10 = {agg['mrr@10']:.4f}  R@10 = {agg['recall@10']:.4f}  R@50 = {agg['recall@50']:.4f}")
    if prev is not None:
        drift = abs(prev - agg["ndcg@10"])
        status = "OK" if drift <= 0.001 else "DRIFT"
        print(f"reproducibility vs previous nDCG@10 {prev:.4f}: |drift| = {drift:.5f} [{status}]")


if __name__ == "__main__":
    main()
