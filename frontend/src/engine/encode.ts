// In-browser query encoder: all-MiniLM-L6-v2 via transformers.js, WebGPU with a
// WASM fallback. The backend is DETECTED at runtime (never asserted) so the
// on-device badge can show the truth. Model weights stream from the Hugging Face
// CDN and cache in the browser after first load — neither Prism's host pays that
// bandwidth.

import { pipeline, env, type FeatureExtractionPipeline } from '@huggingface/transformers'

// Allow remote model download from the HF CDN; do not require local models.
env.allowLocalModels = false

export type Backend = 'webgpu' | 'wasm'

let extractor: FeatureExtractionPipeline | null = null
let backend: Backend = 'wasm'

export function getBackend(): Backend {
  return backend
}

async function webgpuAvailable(): Promise<boolean> {
  const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu
  if (!gpu) return false
  try {
    const adapter = await gpu.requestAdapter()
    return !!adapter
  } catch {
    return false
  }
}

// The transformers.js `pipeline` overloads form a union too large for tsc to
// represent (TS2590); calling through a loosened signature sidesteps it.
const makePipeline = pipeline as unknown as (
  task: string,
  model: string,
  opts: Record<string, unknown>,
) => Promise<FeatureExtractionPipeline>

export async function initEncoder(onProgress?: (p: number) => void): Promise<Backend> {
  backend = (await webgpuAvailable()) ? 'webgpu' : 'wasm'
  extractor = await makePipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
    device: backend,
    progress_callback: (info: { status?: string; progress?: number }) => {
      if (onProgress && info?.status === 'progress' && typeof info.progress === 'number') {
        onProgress(info.progress)
      }
    },
  })
  return backend
}

export async function encodeQuery(text: string): Promise<Float32Array> {
  if (!extractor) await initEncoder()
  const out = await extractor!(text, { pooling: 'mean', normalize: true })
  return out.data as Float32Array
}
