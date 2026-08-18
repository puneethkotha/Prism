// Okapi BM25, an exact mirror of eval/ir/bm25.py (same tokenizer, k1=1.5, b=0.75).
// Built in-browser from the shipped docs so server and client BM25 rankings match.

export function tokenize(text: string): string[] {
  return (text || '').toLowerCase().match(/[a-z0-9]+/g) ?? []
}

export class BM25 {
  private k1: number
  private b: number
  private nDocs: number
  private avgdl: number
  private docLen: number[]
  private idf: Map<string, number>
  private postings: Map<string, Array<[number, number]>> // term -> [docIdx, tf]

  constructor(corpusTokens: string[][], k1 = 1.5, b = 0.75) {
    this.k1 = k1
    this.b = b
    this.nDocs = corpusTokens.length
    this.docLen = corpusTokens.map((t) => t.length)
    const totalLen = this.docLen.reduce((a, c) => a + c, 0)
    this.avgdl = this.nDocs ? totalLen / this.nDocs : 0

    const df = new Map<string, number>()
    this.postings = new Map()
    corpusTokens.forEach((toks, docIdx) => {
      const counts = new Map<string, number>()
      for (const t of toks) counts.set(t, (counts.get(t) ?? 0) + 1)
      for (const [t, c] of counts) {
        df.set(t, (df.get(t) ?? 0) + 1)
        if (!this.postings.has(t)) this.postings.set(t, [])
        this.postings.get(t)!.push([docIdx, c])
      }
    })

    this.idf = new Map()
    for (const [term, freq] of df) {
      this.idf.set(term, Math.log((this.nDocs - freq + 0.5) / (freq + 0.5) + 1.0))
    }
  }

  scoreQuery(query: string): Map<number, number> {
    const scores = new Map<number, number>()
    for (const term of tokenize(query)) {
      const idf = this.idf.get(term)
      if (idf === undefined) continue
      const posting = this.postings.get(term)
      if (!posting) continue
      for (const [docIdx, tf] of posting) {
        const dl = this.docLen[docIdx]
        const denom = tf + this.k1 * (1 - this.b + (this.b * dl) / this.avgdl)
        scores.set(docIdx, (scores.get(docIdx) ?? 0) + (idf * (tf * (this.k1 + 1))) / denom)
      }
    }
    return scores
  }

  topK(query: string, k: number): number[] {
    const scores = this.scoreQuery(query)
    return [...scores.entries()].sort((a, b) => b[1] - a[1]).slice(0, k).map((x) => x[0])
  }
}
