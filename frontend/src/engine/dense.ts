// Dense retrieval over the 1-bit binary index (index.bin), matching
// eval/pipeline.py: binarize(emb > 0) packed MSB-first (numpy.packbits order),
// Hamming distance via XOR + popcount, and an asymmetric float-query rescore
// (float query vs +/-1 binary docs) to recover quality — the recovery mechanism
// the recall-vs-compression curve quantifies.

const DIM = 384
const BYTES = DIM / 8 // 48

const POPCOUNT = new Uint8Array(256)
for (let i = 0; i < 256; i++) POPCOUNT[i] = (i & 1) + POPCOUNT[i >> 1]

export class DenseIndex {
  private data: Uint8Array
  readonly n: number

  constructor(bytes: Uint8Array, n: number) {
    this.data = bytes
    this.n = n
  }

  // Pack a float32 query the same way numpy.packbits packs emb>0 (MSB-first).
  static packQuery(vec: Float32Array): Uint8Array {
    const out = new Uint8Array(BYTES)
    for (let d = 0; d < DIM; d++) {
      if (vec[d] > 0) out[d >> 3] |= 1 << (7 - (d & 7))
    }
    return out
  }

  // Hamming top-k (returns doc indices, closest first).
  hammingTopK(qbits: Uint8Array, k: number): number[] {
    const n = this.n
    const dist = new Int32Array(n)
    for (let i = 0; i < n; i++) {
      const base = i * BYTES
      let d = 0
      for (let b = 0; b < BYTES; b++) d += POPCOUNT[this.data[base + b] ^ qbits[b]]
      dist[i] = d
    }
    const idx = Array.from({ length: n }, (_, i) => i)
    idx.sort((a, b) => dist[a] - dist[b])
    return idx.slice(0, k)
  }

  // Asymmetric rescore: float query . sign(doc bits) over the candidate set.
  rescore(candidates: number[], qvec: Float32Array): number[] {
    const scored = candidates.map((docIdx) => {
      const base = docIdx * BYTES
      let s = 0
      for (let d = 0; d < DIM; d++) {
        const bit = (this.data[base + (d >> 3)] >> (7 - (d & 7))) & 1
        s += bit ? qvec[d] : -qvec[d]
      }
      return [docIdx, s] as [number, number]
    })
    scored.sort((a, b) => b[1] - a[1])
    return scored.map((x) => x[0])
  }
}
