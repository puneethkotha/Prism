"""Build the static assets the in-browser engine loads (Phase 5).

Writes to frontend/public/:
  index.bin    N x 48 uint8 binary vectors (packbits of embedding>0), row order = ids
  meta.json    { n, dim, ids: [...] }  (dim = 384)
  docs.json    [ {id, asin, title, text} ]  (text truncated; browser builds BM25 + reranks)
  qrels.json   { qid: { docid: grade } }    (for live in-browser nDCG@10)
  queries.json [ {qid, query, class} ]      (the demo query set)

The browser builds the Okapi BM25 index from docs.json at load using the same
algorithm as eval/ir/bm25.py (frontend/src/engine/bm25.ts), guaranteeing parity
without shipping a large prebuilt postings file. Dense retrieval uses index.bin
with Hamming distance; rescore/rerank recover the quality the compression curve
quantifies.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from corpus import Corpus  # noqa: E402

HERE = Path(__file__).parent
PUB = HERE.parent / "frontend" / "public"
TEXT_LEN = 260


def main():
    corpus = Corpus()
    emb = corpus.emb.astype(np.float32)
    N, D = emb.shape

    binq = np.packbits((emb > 0).astype(np.uint8), axis=1)  # (N, 48)
    (PUB / "index.bin").write_bytes(binq.tobytes())

    (PUB / "meta.json").write_text(json.dumps({"n": N, "dim": D, "ids": corpus.ids}))

    docs = [{"id": d["id"], "asin": d["asin"], "title": d["title"][:120], "text": d["text"][:TEXT_LEN]}
            for d in corpus.docs]
    (PUB / "docs.json").write_text(json.dumps(docs))

    # qrels + queries for the demo query set
    qrels: dict[str, dict[str, int]] = {}
    for line in (HERE / "qrels.txt").read_text().splitlines():
        if line.strip():
            qid, _z, docid, grade = line.split()
            qrels.setdefault(qid, {})[docid] = int(grade)
    (PUB / "qrels.json").write_text(json.dumps(qrels))

    queries = []
    for line in (HERE / "queries.tsv").read_text().splitlines()[1:]:
        if line.strip():
            qid, query, cls = line.split("\t")
            if any(g >= 2 for g in qrels.get(qid, {}).values()):
                queries.append({"qid": qid, "query": query, "class": cls})
    (PUB / "queries.json").write_text(json.dumps(queries))

    def mb(p): return round((PUB / p).stat().st_size / 1e6, 3)
    print(f"index.bin   {mb('index.bin')} MB  ({N} x {D//8} bytes)")
    print(f"docs.json   {mb('docs.json')} MB")
    print(f"qrels.json  {mb('qrels.json')} MB")
    print(f"queries.json {mb('queries.json')} MB ({len(queries)} demo queries)")
    print(f"meta.json   {mb('meta.json')} MB")


if __name__ == "__main__":
    main()
