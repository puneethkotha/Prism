# Prism

A two-stage hybrid retriever — BM25 + dense → RRF → cross-encoder rerank — with a
measured per-stage nDCG@10 lift, and a fully on-device build that runs the same
pipeline in the browser and recomputes nDCG@10 live over a committed qrels set.
The measurement is the product: every published number comes from the committed
harness (`eval/`) run against a committed judgment set, cross-checked against
`pytrec_eval`.

Corpus: 12,000 Amazon Electronics product records (Amazon Reviews 2023 metadata).

## Retrieval quality (measured)

56 queries with at least one relevant (graded ≥ 2) doc; exponential-gain nDCG@10;
MRR/Recall count grade ≥ 2 as relevant. 1000-sample bootstrap 95% CI on nDCG@10;
paired randomization test on stage-to-stage nDCG@10 deltas.

| Stage | nDCG@10 | MRR@10 | Recall@10 | Recall@50 |
|---|---|---|---|---|
| dense only | 0.531 (95% CI 0.468–0.590) | 0.640 | 0.380 | 0.773 |
| + BM25 + RRF | **0.594** (0.530–0.657) | 0.665 | 0.419 | **0.962** |
| + cross-encoder rerank | 0.580 (0.522–0.636) | 0.665 | **0.459** | 0.962 |

Significance (paired randomization on per-query nDCG@10):
`+BM25+RRF vs dense p = 0.007` (significant); `+rerank vs +RRF p = 0.53`;
`+rerank vs dense p = 0.10`.

Read this honestly:

- **BM25+RRF is the real win** on this corpus: +0.063 nDCG@10 (p = 0.007) and
  Recall@50 0.773 → 0.962. Dense-only misses lexically-obvious matches; the BM25
  leg recovers them.
- **The cross-encoder rerank raises Recall@10 (0.380 → 0.459) but not nDCG@10**
  under this judge. The default qrels judge is lexical by construction (see
  `eval/agreement.md`), so a semantic reranker that reorders by meaning is judged
  conservatively. This is reported as measured, not massaged. `bge-reranker-v2-m3`
  (the Apache-2.0 server ceiling) is wired as an alternative (`PRISM_RERANKER=bge`);
  the default and browser reranker is `ms-marco-MiniLM-L-6-v2` (Apache-2.0).

Metric plumbing is validated against `pytrec_eval` (trec_eval) on every run:
linear-gain nDCG@10 and Recall match to < 1e-15
(`eval/results/summary.json → pytrec_eval_crosscheck_max_abs_diff`).

## Recall vs compression (measured)

`eval/compression.py`, same 12,000-doc corpus. Retention is nDCG@10 relative to
float32.

| Config | bytes/vec | index size | compression | nDCG@10 | Recall@10 | Recall@50 | retention |
|---|---|---|---|---|---|---|---|
| float32 | 1536 | 18.43 MB | 1× | 0.531 | 0.380 | 0.773 | 1.000 |
| float16 (halfvec) | 768 | 9.22 MB | 2× | 0.531 | 0.380 | 0.773 | 1.000 |
| int8 (scalar) | 384 | 4.61 MB | 4× | 0.531 | 0.395 | 0.768 | 1.001 |
| binary (1-bit) | 48 | 0.58 MB | 32× | 0.442 | 0.300 | 0.691 | 0.833 |
| binary + rescore | 48 | 0.58 MB | 32× | 0.499 | 0.333 | 0.709 | 0.939 |
| binary + rerank | 48 | 0.58 MB | 32× | 0.546 | 0.399 | 0.683 | 1.029 |

int8 gives 4× at ~100% retention; binary alone loses ~17% nDCG@10; an asymmetric
float rescore of the Hamming shortlist recovers to ~94%, and a cross-encoder
rerank of the shortlist recovers fully. The on-device index is the 48-byte binary
vector: **18.4 MB float32 → 0.58 MB binary (32×)** for 12,000 docs (≈ 1.2 MB at
25,000 docs).

## Latency (measured)

- Harness, per query (exact numpy dense + in-memory BM25): dense 0.5 ms, BM25 6.7 ms,
  RRF 0.06 ms, rerank (50 pairs) 328 ms p50 on this machine (CPU/MPS).
- Server reference (FastAPI + pgvector, encode + kNN): dense p50 11 ms, p95 17 ms.
- Browser: cold model load streams from the HF CDN (~23 MB, cached after first
  load); warm per-query encode/dense/BM25/rerank are shown live in the demo's
  metrics rail. WebGPU vs WASM is detected at runtime and shown honestly.

## Judgment set (how the numbers are made honest)

- **Pooling:** union of dense / BM25 / hybrid top-20 per query (depth-20 TREC
  pooling) → 2,100 judged pairs (`eval/pool.py`).
- **Grading 0–3:** human-authored per-query relevance criteria (product type +
  attributes + exclusions, `eval/query_intents.json`) applied to product text
  (`eval/label.py`). An LLM-judge path (UMBRELA prompt, `eval/label_llm.py`) is
  provided but was not run (no API key in this environment).
- **Human spot-check:** 52 pairs graded by hand, blind to the heuristic grade.
  Quadratic-weighted Cohen's κ = **0.736** (substantial); within-1 agreement 0.92;
  binary-relevance κ = 0.577. Full method and caveats in `eval/agreement.md`.
- **Scope:** these labels support *relative* stage comparison, not absolute
  human-grade truth. The lexical bias of the default judge is stated, not hidden.

## Architecture

```
query ──► MiniLM q-vec ─┐                        ┌─ BM25 (Okapi) ─┐
                        ├─ dense kNN (top-100) ───┤                ├─ RRF (k=60) ─► top-50
                        └────────────────────────┘  lexical top-100┘        │
                                                                            ▼
                                              cross-encoder rerank (ms-marco-MiniLM) ─► top-10
```

- **Server reference** (`backend/`): FastAPI + async SQLAlchemy + pgvector. Dense
  via pgvector; BM25 via `tsvector`/`ts_rank_cd` (documented fallback — not true
  BM25; ParadeDB `pg_search` is the production option, wired behind a flag); RRF in
  `fuse.py`; rerank in `rerank.py`. `GET /search?q=…&stage=dense|hybrid|rerank`.
- **On-device build** (`frontend/src/engine/`): transformers.js MiniLM query
  encoder (WebGPU, WASM fallback), a 1-bit binary index (`index.bin`) with Hamming
  + asymmetric rescore, in-browser Okapi BM25, RRF, and the ms-marco-MiniLM ONNX
  cross-encoder — all mirroring the Python harness so browser and server rankings
  are comparable. nDCG@10 is recomputed in-browser against the shipped `qrels.json`.
  No backend on the critical path; $0 to serve on Cloudflare Pages / GitHub Pages.

Phase-0 fix: embeddings now cover the real product text (`title + raw_text`), not
the synthesized tag string the original pipeline embedded. The circular tag
precision/recall headline (`generate_human_labels`) was removed; tag extraction is
a preprocessing detail, not a quality claim.

## Reproduce

```bash
# 1. Postgres + pgvector
docker run -d --name prism-pg -e POSTGRES_USER=prism -e POSTGRES_PASSWORD=prism \
  -e POSTGRES_DB=prism -p 5432:5432 pgvector/pgvector:pg17

# 2. Backend deps + corpus
cd backend && python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/load_dataset.py --limit 12000   # Amazon Electronics metadata
python scripts/tag_from_text.py                 # rule tags (preprocessing)
python scripts/embed.py                          # embed product text (Phase-0 fix)

# 3. IR harness (numbers)
cd ../eval && pip install -r requirements.txt
python corpus.py                 # cache embeddings + docs from the DB
python pool.py                   # depth-20 pool
python label.py                  # graded qrels.txt
python run_baseline.py           # dense-only baseline (reproducible to +/-0.001)
python run_all.py                # full ladder + CIs + significance + pytrec_eval check
python compression.py            # recall-vs-compression curve
python build_ondevice_assets.py  # frontend/public/{index.bin,docs.json,qrels.json,...}

# 4. Demo
cd ../frontend && npm install && npm run build   # or: npm run dev
```

## Layout

```
backend/   FastAPI reference: dense (pgvector) + lexical + fuse + rerank services
eval/      IR harness: pooling, grading, metrics (pytrec_eval-checked), curves, assets
  ir/      portable BM25 + RRF mirrored by the browser engine
frontend/  React demo; src/engine/ = the on-device retriever (encode/dense/bm25/rrf/rerank/ndcg)
```

## Tests

`cd backend && pytest tests/` — endpoint tests across all three stages, tag schema,
384-dim embeddings, pgvector ordering, dense latency. The fixture self-seeds a
small synthetic corpus if the DB is empty, so the suite runs anywhere (CI included).
