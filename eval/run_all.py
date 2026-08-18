"""Run the full retrieval ladder and publish the per-stage IR report.

Stages: dense-only -> +BM25+RRF -> +cross-encoder rerank.
For each: nDCG@10, MRR@10, Recall@10, Recall@50, per-query and mean, with a
1000-sample bootstrap 95% CI on nDCG@10 and a paired randomization test on the
stage-to-stage nDCG@10 deltas. Correctness of the metric plumbing is
cross-checked against pytrec_eval (trec_eval).

Writes eval/results/{dense_only,hybrid,rerank}.json and eval/results/summary.json.
"""
from __future__ import annotations

import sys
import json
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from corpus import Corpus, CACHE  # noqa: E402
import pipeline as P  # noqa: E402
import metrics as M  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_qrels() -> M.Qrels:
    qrels: M.Qrels = {}
    for line in (HERE / "qrels.txt").read_text().splitlines():
        if not line.strip():
            continue
        qid, _z, docid, grade = line.split()
        qrels.setdefault(qid, {})[docid] = int(grade)
    return qrels


def load_queries():
    qids = json.loads((CACHE / "qids.json").read_text())
    qembs = np.load(CACHE / "qemb.npy")
    texts = {}
    for line in (HERE / "queries.tsv").read_text().splitlines()[1:]:
        if line.strip():
            qid, query, _c = line.split("\t")
            texts[qid] = query
    return qids, qembs, texts


def build_runs(corpus, qids, qembs, texts):
    """Return runs for dense, hybrid, rerank as qid -> [(docid, score)]."""
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(RERANK_MODEL)

    dense_run, hybrid_run, rerank_run = {}, {}, {}
    lat = {"dense": [], "bm25": [], "rrf": [], "rerank": []}

    for qid, qv in zip(qids, qembs):
        query = texts[qid]

        t = time.perf_counter()
        dscores = P.dense_scores(corpus, qv)
        didx = P.topk_from_scores(dscores, 100)
        lat["dense"].append((time.perf_counter() - t) * 1000)
        dense_run[qid] = [(str(corpus.ids[i]), float(dscores[i])) for i in didx]

        t = time.perf_counter()
        bidx_scores = corpus.bm25.top_k(query, 100)
        lat["bm25"].append((time.perf_counter() - t) * 1000)
        bidx = [i for i, _ in bidx_scores]

        t = time.perf_counter()
        from ir.rrf import rrf_fuse
        fused = rrf_fuse([didx, bidx])
        lat["rrf"].append((time.perf_counter() - t) * 1000)
        hybrid_run[qid] = [(str(corpus.ids[i]), float(s)) for i, s in fused[:100]]

        fused_idx = [i for i, _ in fused]
        shortlist = fused_idx[:P.FUSE_N]
        pairs = [[query, corpus.text(i)] for i in shortlist]
        t = time.perf_counter()
        cscores = ce.predict(pairs, convert_to_numpy=True, show_progress_bar=False)
        lat["rerank"].append((time.perf_counter() - t) * 1000)
        order = np.argsort(-cscores)
        rerank_run[qid] = [(str(corpus.ids[shortlist[i]]), float(cscores[i])) for i in order]

    return dense_run, hybrid_run, rerank_run, lat


def summarize(name, qrels, run, keys):
    pq = M.per_query(qrels, run)
    agg = M.aggregate(pq)
    ndcgs = [pq[q]["ndcg@10"] for q in keys]
    lo, hi = M.bootstrap_ci(ndcgs)
    return {
        "stage": name,
        "n_queries": len(keys),
        "mean": {k: round(v, 4) for k, v in agg.items()},
        "ndcg@10_ci95": [round(lo, 4), round(hi, 4)],
        "per_query": {q: {k: round(v, 4) for k, v in pq[q].items()} for q in keys},
    }


def pctl(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def main():
    corpus = Corpus()
    qrels = load_qrels()
    qids, qembs, texts = load_queries()

    # evaluate over queries with >=1 relevant doc (grade>=2), standard practice
    keys = [q for q in qids if any(g >= 2 for g in qrels.get(q, {}).values())]

    print(f"building runs for {len(qids)} queries (evaluating on {len(keys)} with relevant docs)...")
    dense_run, hybrid_run, rerank_run, lat = build_runs(corpus, qids, qembs, texts)

    # restrict qrels to evaluated keys for metric functions
    qrels_eval = {q: qrels[q] for q in keys}

    dense = summarize("dense_only", qrels_eval, dense_run, keys)
    hybrid = summarize("hybrid_rrf", qrels_eval, hybrid_run, keys)
    rerank = summarize("rerank", qrels_eval, rerank_run, keys)

    # paired significance on nDCG@10 deltas
    d_ndcg = [dense["per_query"][q]["ndcg@10"] for q in keys]
    h_ndcg = [hybrid["per_query"][q]["ndcg@10"] for q in keys]
    r_ndcg = [rerank["per_query"][q]["ndcg@10"] for q in keys]
    p_hd = M.paired_randomization_test(h_ndcg, d_ndcg)
    p_rh = M.paired_randomization_test(r_ndcg, h_ndcg)
    p_rd = M.paired_randomization_test(r_ndcg, d_ndcg)

    # latency (per-query, ms)
    lat_summary = {
        stage: {"p50": round(pctl(v, 0.50), 2), "p95": round(pctl(v, 0.95), 2), "mean": round(sum(v) / len(v), 2)}
        for stage, v in lat.items()
    }

    # pytrec_eval cross-check (validates the metric plumbing)
    xcheck = M.crosscheck_with_pytrec(qrels_eval, rerank_run)

    for obj, fname in [(dense, "dense_only.json"), (hybrid, "hybrid.json"), (rerank, "rerank.json")]:
        (RESULTS / fname).write_text(json.dumps(obj, indent=2))

    summary = {
        "corpus_docs": len(corpus.ids),
        "n_queries_total": len(qids),
        "n_queries_evaluated": len(keys),
        "reranker": RERANK_MODEL,
        "ladder": {
            "dense_only": dense["mean"] | {"ndcg@10_ci95": dense["ndcg@10_ci95"]},
            "hybrid_rrf": hybrid["mean"] | {"ndcg@10_ci95": hybrid["ndcg@10_ci95"]},
            "rerank": rerank["mean"] | {"ndcg@10_ci95": rerank["ndcg@10_ci95"]},
        },
        "significance_ndcg@10": {
            "hybrid_vs_dense_p": round(p_hd, 4),
            "rerank_vs_hybrid_p": round(p_rh, 4),
            "rerank_vs_dense_p": round(p_rd, 4),
        },
        "stage_latency_ms": lat_summary,
        "pytrec_eval_crosscheck_max_abs_diff": xcheck,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
