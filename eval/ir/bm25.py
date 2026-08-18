"""Okapi BM25 over an in-memory corpus.

Deliberately small and dependency-free so the exact same algorithm can be
mirrored in TypeScript for the on-device build (frontend/src/engine/bm25.ts).
The tokenizer is intentionally trivial (lowercase, split on non-alphanumeric)
so Python and JS produce identical token streams.

Parameters are the standard defaults: k1=1.5, b=0.75.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_len = [len(toks) for toks in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

        # term frequency per doc and document frequency per term
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = defaultdict(int)
        for toks in corpus_tokens:
            counts: dict[str, int] = defaultdict(int)
            for t in toks:
                counts[t] += 1
            self.tf.append(dict(counts))
            for t in counts:
                df[t] += 1
        self.df = dict(df)

        # BM25+ style idf with the standard 0.5 smoothing, floored at 0
        self.idf: dict[str, float] = {}
        for term, freq in self.df.items():
            self.idf[term] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

        # inverted index: term -> list of (doc_id, tf)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, counts in enumerate(self.tf):
            for term, c in counts.items():
                self.postings[term].append((doc_id, c))

    def score_query(self, query: str) -> dict[int, float]:
        q_terms = tokenize(query)
        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self.postings.get(term, ()):  # type: ignore[arg-type]
                dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[doc_id] += idf * (tf * (self.k1 + 1)) / denom
        return dict(scores)

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.score_query(query)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def export_index(self) -> dict:
        """Serialize to the compact JSON structure the browser BM25 consumes."""
        return {
            "k1": self.k1,
            "b": self.b,
            "n_docs": self.n_docs,
            "avgdl": self.avgdl,
            "doc_len": self.doc_len,
            "idf": self.idf,
            "postings": {t: p for t, p in self.postings.items()},
        }
