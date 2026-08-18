// On-device retrieval engine orchestrator. Loads the static assets, runs the
// three switchable stages entirely client-side, and reports per-stage timings
// plus live nDCG@10 / MRR@10 / Recall against the shipped qrels.
//
//   dense   = binary Hamming top-100 + asymmetric float rescore
//   hybrid  = dense + in-browser BM25, fused with RRF (k=60)
//   rerank  = hybrid top-50 reranked by the ms-marco-MiniLM cross-encoder
//
// All algorithms mirror the Python harness (eval/) so browser and server
// rankings are comparable and the live nDCG is the real metric, not a lookup.

import { BM25, tokenize } from './bm25'
import { DenseIndex } from './dense'
import { rrfFuse } from './rrf'
import { encodeQuery, initEncoder, getBackend, type Backend } from './encode'
import { initReranker, rerank as ceRerank } from './rerank'
import { ndcgAtK, mrrAtK, recallAtK, type Rels } from './ndcg'

export type Stage = 'dense' | 'hybrid' | 'rerank'

export interface ResultRow {
  id: string
  asin: string
  title: string
  rank: number
  denseRank: number | null
  bm25Rank: number | null
  rrfScore: number | null
  ceScore: number | null
}

export interface SearchOutput {
  stage: Stage
  results: ResultRow[]
  timings: Record<string, number>
  metrics: { 'ndcg@10': number; 'mrr@10': number; 'recall@10': number; 'recall@50': number } | null
  backend: Backend
}

interface Doc { id: number; asin: string; title: string; text: string }

const CAND = 100
const FUSE_N = 50
const base = import.meta.env.BASE_URL

export class PrismEngine {
  private dense!: DenseIndex
  private bm25!: BM25
  private docs!: Doc[]
  private ids!: number[]
  private idStr!: string[]
  private qrels: Record<string, Rels> = {}
  private rerankerReady = false
  loaded = false

  async load(onProgress?: (p: number) => void): Promise<Backend> {
    const [meta, indexBuf, docs, qrels] = await Promise.all([
      fetch(`${base}meta.json`).then((r) => r.json()),
      fetch(`${base}index.bin`).then((r) => r.arrayBuffer()),
      fetch(`${base}docs.json`).then((r) => r.json()),
      fetch(`${base}qrels.json`).then((r) => r.json()),
    ])
    this.ids = meta.ids
    this.idStr = this.ids.map(String)
    this.dense = new DenseIndex(new Uint8Array(indexBuf), meta.n)
    this.docs = docs
    this.bm25 = new BM25(this.docs.map((d) => tokenize(`${d.title}. ${d.text}`)))
    this.qrels = qrels
    const backend = await initEncoder(onProgress)
    this.loaded = true
    return backend
  }

  private toRows(order: number[], diag: {
    denseRank: Map<number, number>
    bm25Rank: Map<number, number>
    rrf: Map<number, number>
    ce: Map<number, number>
  }, k: number): ResultRow[] {
    return order.slice(0, k).map((idx, i) => ({
      id: this.idStr[idx],
      asin: this.docs[idx].asin,
      title: this.docs[idx].title,
      rank: i + 1,
      denseRank: diag.denseRank.get(idx) ?? null,
      bm25Rank: diag.bm25Rank.get(idx) ?? null,
      rrfScore: diag.rrf.has(idx) ? diag.rrf.get(idx)! : null,
      ceScore: diag.ce.has(idx) ? diag.ce.get(idx)! : null,
    }))
  }

  private metricsFor(qid: string | null, order: number[]) {
    if (!qid || !this.qrels[qid]) return null
    const rels = this.qrels[qid]
    const ranked = order.map((idx) => this.idStr[idx])
    return {
      'ndcg@10': ndcgAtK(ranked, rels, 10),
      'mrr@10': mrrAtK(ranked, rels, 10),
      'recall@10': recallAtK(ranked, rels, 10),
      'recall@50': recallAtK(ranked, rels, 50),
    }
  }

  async search(query: string, stage: Stage, k = 10, qid: string | null = null): Promise<SearchOutput> {
    const timings: Record<string, number> = {}
    let t = performance.now()
    const qvec = await encodeQuery(query)
    timings.encode = performance.now() - t

    // dense leg: binary Hamming + asymmetric rescore
    t = performance.now()
    const qbits = DenseIndex.packQuery(qvec)
    const hammingCand = this.dense.hammingTopK(qbits, CAND)
    const denseOrder = this.dense.rescore(hammingCand, qvec)
    timings.dense = performance.now() - t
    const denseRank = new Map(denseOrder.map((idx, i) => [idx, i + 1]))

    const bm25Rank = new Map<number, number>()
    const rrf = new Map<number, number>()
    const ce = new Map<number, number>()

    let order = denseOrder

    if (stage !== 'dense') {
      t = performance.now()
      const bm25Order = this.bm25.topK(query, CAND)
      timings.bm25 = performance.now() - t
      bm25Order.forEach((idx, i) => bm25Rank.set(idx, i + 1))

      t = performance.now()
      const fused = rrfFuse([denseOrder, bm25Order])
      timings.rrf = performance.now() - t
      fused.forEach(([idx, s]) => rrf.set(idx, s))
      const fusedOrder = fused.map(([idx]) => idx)
      order = fusedOrder

      if (stage === 'rerank') {
        if (!this.rerankerReady) {
          await initReranker(getBackend())
          this.rerankerReady = true
        }
        const shortlist = fusedOrder.slice(0, FUSE_N)
        const texts = shortlist.map((idx) => `${this.docs[idx].title}. ${this.docs[idx].text}`)
        t = performance.now()
        const reranked = await ceRerank(query, shortlist, texts)
        timings.rerank = performance.now() - t
        reranked.forEach((idx, i) => ce.set(idx, FUSE_N - i))
        order = reranked
      }
    }

    return {
      stage,
      results: this.toRows(order, { denseRank, bm25Rank, rrf, ce }, k),
      timings,
      metrics: this.metricsFor(qid, order),
      backend: getBackend(),
    }
  }
}
