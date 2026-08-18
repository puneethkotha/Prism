// In-browser cross-encoder rerank: Xenova/ms-marco-MiniLM-L-6-v2 (ONNX,
// Apache-2.0) — the same model used server-side, so rankings are comparable.
// Only ONNX-exported cross-encoders load in transformers.js; a raw PyTorch
// checkpoint would not. Scores the fused top-N (query, doc) pairs and returns
// the reordered doc indices.

import { AutoTokenizer, AutoModelForSequenceClassification } from '@huggingface/transformers'
import type { Backend } from './encode'

const MODEL = 'Xenova/ms-marco-MiniLM-L-6-v2'

let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>> | null = null
let model: Awaited<ReturnType<typeof AutoModelForSequenceClassification.from_pretrained>> | null = null

export async function initReranker(backend: Backend, onProgress?: (p: number) => void): Promise<void> {
  tokenizer = await AutoTokenizer.from_pretrained(MODEL)
  model = await AutoModelForSequenceClassification.from_pretrained(MODEL, {
    device: backend,
    progress_callback: (info: { status?: string; progress?: number }) => {
      if (onProgress && info?.status === 'progress' && typeof info.progress === 'number') {
        onProgress(info.progress)
      }
    },
  })
}

// candidates: doc indices; texts: parallel doc texts. Returns reordered indices.
export async function rerank(query: string, candidates: number[], texts: string[]): Promise<number[]> {
  if (!tokenizer || !model) throw new Error('reranker not initialized')
  if (candidates.length === 0) return []
  const queries = candidates.map(() => query)
  const inputs = tokenizer(queries, { text_pair: texts, padding: true, truncation: true })
  const output = await model(inputs)
  const logits = output.logits.data as Float32Array // one score per pair
  const order = candidates.map((docIdx, i) => [docIdx, logits[i]] as [number, number])
  order.sort((a, b) => b[1] - a[1])
  return order.map((x) => x[0])
}
