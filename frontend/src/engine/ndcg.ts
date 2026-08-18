// Live IR metrics recomputed in-browser against the shipped qrels — mirror of
// eval/metrics.py. Exponential-gain nDCG@10, MRR@10 (rel>=2), Recall@10/@50.

export type Rels = Record<string, number>

function dcg(gains: number[]): number {
  return gains.reduce((acc, g, i) => acc + g / Math.log2(i + 2), 0)
}

export function ndcgAtK(rankedIds: string[], rels: Rels, k: number): number {
  const gain = (r: number) => Math.pow(2, r) - 1
  const top = rankedIds.slice(0, k)
  const dcgVal = dcg(top.map((d) => gain(rels[d] ?? 0)))
  const ideal = Object.values(rels).sort((a, b) => b - a).slice(0, k)
  const idcg = dcg(ideal.map(gain))
  return idcg > 0 ? dcgVal / idcg : 0
}

export function mrrAtK(rankedIds: string[], rels: Rels, k: number, thresh = 2): number {
  const top = rankedIds.slice(0, k)
  for (let i = 0; i < top.length; i++) if ((rels[top[i]] ?? 0) >= thresh) return 1 / (i + 1)
  return 0
}

export function recallAtK(rankedIds: string[], rels: Rels, k: number, thresh = 2): number {
  const total = Object.values(rels).filter((r) => r >= thresh).length
  if (total === 0) return 0
  const hits = rankedIds.slice(0, k).filter((d) => (rels[d] ?? 0) >= thresh).length
  return hits / total
}
