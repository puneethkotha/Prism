# Judgment set: method, agreement, and honest caveats

Every published Prism retrieval number is computed by the committed harness from
the committed `qrels.txt`. This file documents exactly how those judgments were
made and how far you should trust them.

## How the qrels were built

1. **Pooling (TREC-style, depth 20).** For each of the 60 queries in
   `queries.tsv`, we ran dense-only, BM25-only and hybrid (RRF) and took the
   union of each system's top-20 into a per-query pool (`pool.py`). This yields
   **2,100 query-document pairs** to judge (min/mean/max pool size 26/35/51). No
   single system is favored: every system's top docs get judged, so a system is
   never silently penalized for surfacing an unpooled doc.

2. **Graded labels 0-3.** Each pooled pair was graded by a deterministic,
   auditable judge (`label.py`) driven by human-authored relevance criteria per
   query (`query_intents.json`): a required product **type**, attributes that
   **lift** the grade, and an **exclude** list that caps accessories / wrong-type
   / negated items. This mirrors a TREC assessor's topic + narrative. Grade
   histogram over the pool: `{0: 680, 1: 792, 2: 307, 3: 321}`; 56/60 queries
   have at least one relevant (grade >= 2) doc, and evaluation is reported over
   those 56 (standard practice — queries with no relevant docs are uninformative).

3. **Human spot-check + Cohen's kappa.** A stratified random sample was graded by
   hand, blind to the heuristic grade, by reading the actual product title + text
   (`cache/spotcheck_graded.json`):

   | Measure | Value |
   |---|---|
   | Sample size | 52 pairs (2.5% of the pool) |
   | Exact agreement (0-3) | 0.50 |
   | Within-1 agreement | 0.92 |
   | Quadratic-weighted Cohen's kappa | **0.736** (substantial) |
   | Binary-relevance kappa (rel >= 2) | 0.577 (moderate) |

## Honest caveats — read these before quoting any number

- **The default judge is lexical by construction.** It matches type/attribute
  keywords in the product text, so it modestly **favors lexical retrieval**
  (BM25 and the hybrid's BM25 leg). Concretely: the BM25+RRF nDCG@10 lift is
  real and significant, but a lexical judge is the friendliest possible judge for
  it. The cross-encoder rerank, which reorders by semantic relevance, is
  correspondingly judged **conservatively** — which is visible in the results
  (rerank lifts Recall@10 but not nDCG@10 under this judge). We report this as
  measured rather than massaging the judge to produce a nicer ladder.
- **Scope: relative comparison, not absolute truth.** These labels support
  comparing *stages of the same system* on the same pool. They are not
  human-grade absolute relevance. This is the scope the literature supports for
  automatic/assisted judgments (UMBRELA / TREC 2024 RAG show LLM-induced *system
  rankings* correlate with manual ones), and it is the scope we claim. The
  counter-view — "Don't Use LLMs to Make Relevance Judgments" (Faggioli et al.)
  — is exactly why the human spot-check and kappa exist and why we avoid
  absolute-quality claims.
- **The spot-check is portfolio-scale (2.5%), below the ~16% the literature
  suggests for a 95%-confidence quality estimate.** The harness scales to a
  larger spot-check without code changes; 2.5% is what was hand-graded here.
- **An LLM-judge path is provided but was not run.** `label_llm.py` implements an
  UMBRELA-style graded prompt for an Anthropic model. No API key was available in
  this environment, so it was not executed; the reproducible default is the
  heuristic judge above. Swapping judges is a one-file change and re-runs the
  whole ladder.

## Reproducing

```
python eval/pool.py     # build the pool
python eval/label.py    # grade -> qrels.txt
python eval/run_all.py  # ladder + CIs + significance + pytrec_eval cross-check
```

The metric plumbing is cross-checked against `pytrec_eval` (trec_eval) on every
run: linear-gain nDCG@10 and Recall match trec_eval to < 1e-15 (see
`results/summary.json -> pytrec_eval_crosscheck_max_abs_diff`).
