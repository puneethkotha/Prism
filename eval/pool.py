"""TREC-style pooling.

For every query, run dense-only, BM25-only and hybrid (RRF); take the union of
each system's top-20 into a per-query pool. Depth-20 pooling keeps labeling
bounded and avoids favoring any single system (every system's top docs get
judged, so no system is silently penalized by unjudged hits in its top-10).

Writes eval/pool.jsonl: one {"qid","query","doc_indices":[...]} per line, and
caches query embeddings to eval/cache/qemb.npy.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from corpus import Corpus, CACHE  # noqa: E402
from encode import encode_batch  # noqa: E402
import pipeline as P  # noqa: E402

POOL_DEPTH = 20
HERE = Path(__file__).parent


def load_queries() -> list[tuple[str, str]]:
    rows = []
    for line in (HERE / "queries.tsv").read_text().splitlines()[1:]:
        if not line.strip():
            continue
        qid, query, _cls = line.split("\t")
        rows.append((qid, query))
    return rows


def main():
    corpus = Corpus()
    queries = load_queries()
    qids = [q[0] for q in queries]
    qtexts = [q[1] for q in queries]

    print(f"encoding {len(qtexts)} queries...")
    qembs = encode_batch(qtexts)
    np.save(CACHE / "qemb.npy", qembs)
    with open(CACHE / "qids.json", "w") as f:
        json.dump(qids, f)

    out = []
    for (qid, query), qv in zip(queries, qembs):
        dense = P.dense_rank(corpus, qv, POOL_DEPTH)
        bm25 = P.bm25_rank(corpus, query, POOL_DEPTH)
        hybrid = P.hybrid_rank(corpus, qv, query, 100)[:POOL_DEPTH]
        pool = sorted(set(dense) | set(bm25) | set(hybrid))
        out.append({"qid": qid, "query": query, "doc_indices": pool})

    with open(HERE / "pool.jsonl", "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")

    sizes = [len(r["doc_indices"]) for r in out]
    print(f"pooled {len(out)} queries; pool size min/mean/max = "
          f"{min(sizes)}/{sum(sizes) / len(sizes):.1f}/{max(sizes)}; total judgments = {sum(sizes)}")


if __name__ == "__main__":
    main()
