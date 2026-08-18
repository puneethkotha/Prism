// Reciprocal Rank Fusion (rank-only, k=60) — mirror of eval/ir/rrf.py.
//   score(d) = sum_i 1 / (k + rank_i(d))

export const RRF_K = 60

export function rrfFuse(rankedLists: number[][], k = RRF_K): Array<[number, number]> {
  const scores = new Map<number, number>()
  for (const list of rankedLists) {
    list.forEach((docIdx, i) => {
      const rank = i + 1
      scores.set(docIdx, (scores.get(docIdx) ?? 0) + 1 / (k + rank))
    })
  }
  return [...scores.entries()].sort((a, b) => b[1] - a[1])
}
