"""Load the corpus (ids, text, embeddings) from Postgres and cache it to disk so
the harness is fast to re-run and independent of the DB after the first load.

Exposes the document text, the float32 embedding matrix (L2-normalized), and a
BM25 index built with the portable Okapi implementation in eval/ir/bm25.py.
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from ir.bm25 import BM25, tokenize  # noqa: E402

CACHE = Path(__file__).parent / "cache"
CACHE.mkdir(exist_ok=True)


def _dsn() -> str:
    return os.getenv("PRISM_DSN", "postgresql://prism:prism@localhost:5432/prism")


def build_cache() -> None:
    import psycopg2
    import psycopg2.extras

    conn = psycopg2.connect(_dsn())
    cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
    cur.execute(
        "SELECT p.id, p.asin, p.title, p.raw_text, pt.tags, pt.embedding::text AS emb "
        "FROM products p JOIN product_tags pt ON pt.product_id = p.id "
        "WHERE pt.embedding IS NOT NULL ORDER BY p.id"
    )
    rows = cur.fetchall()
    cur.close(); conn.close()

    ids, docs, embs = [], [], []
    for r in rows:
        ids.append(int(r["id"]))
        title = r["title"] or ""
        raw = r["raw_text"] or ""
        text = raw if raw.lower().startswith(title.lower()) else f"{title}. {raw}"
        docs.append({
            "id": int(r["id"]),
            "asin": r["asin"],
            "title": title,
            "text": text[:2000],
            "tags": r["tags"],
        })
        vec = np.array(r["emb"].strip("[]").split(","), dtype=np.float32)
        embs.append(vec)

    emb = np.vstack(embs).astype(np.float32)
    # ensure L2-normalized (encoder already normalizes, but be safe)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms

    np.save(CACHE / "emb.npy", emb)
    with open(CACHE / "docs.json", "w") as f:
        json.dump({"ids": ids, "docs": docs}, f)
    print(f"cached {len(ids)} docs, emb shape {emb.shape}")


class Corpus:
    def __init__(self):
        self.emb: np.ndarray = np.load(CACHE / "emb.npy")
        blob = json.loads((CACHE / "docs.json").read_text())
        self.ids: list[int] = blob["ids"]
        self.docs: list[dict] = blob["docs"]
        self.id_to_idx = {doc_id: i for i, doc_id in enumerate(self.ids)}
        self._bm25: BM25 | None = None

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            corpus_tokens = [tokenize(d["text"]) for d in self.docs]
            self._bm25 = BM25(corpus_tokens)
        return self._bm25

    def text(self, idx: int) -> str:
        return self.docs[idx]["text"]


if __name__ == "__main__":
    build_cache()
