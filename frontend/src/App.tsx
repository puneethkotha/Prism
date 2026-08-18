import { useEffect, useRef, useState, useCallback } from 'react'
import { PrismEngine, type Stage, type SearchOutput } from './engine'
import type { Backend } from './engine/encode'
import { StageToggle } from './components/StageToggle'
import { MetricsRail } from './components/MetricsRail'
import { ResultsList } from './components/ResultsList'

interface DemoQuery { qid: string; query: string; class: string }
const INDEX_MB = 0.576

export default function App() {
  const engineRef = useRef<PrismEngine | null>(null)
  const [ready, setReady] = useState(false)
  const [backend, setBackend] = useState<Backend | null>(null)
  const [loadPct, setLoadPct] = useState(0)
  const [query, setQuery] = useState('wireless bluetooth headphones noise cancelling')
  const [qid, setQid] = useState<string | null>('q01')
  const [stage, setStage] = useState<Stage>('rerank')
  const [out, setOut] = useState<SearchOutput | null>(null)
  const [busy, setBusy] = useState(false)
  const [demos, setDemos] = useState<DemoQuery[]>([])

  useEffect(() => {
    const eng = new PrismEngine()
    engineRef.current = eng
    fetch(`${import.meta.env.BASE_URL}queries.json`).then((r) => r.json()).then(setDemos).catch(() => {})
    eng
      .load((p) => setLoadPct(Math.round(p)))
      .then((b) => {
        setBackend(b)
        setReady(true)
      })
      .catch((e) => console.error('engine load failed', e))
  }, [])

  const run = useCallback(
    async (q: string, s: Stage, id: string | null) => {
      const eng = engineRef.current
      if (!eng || !eng.loaded || !q.trim()) return
      setBusy(true)
      try {
        setOut(await eng.search(q, s, 10, id))
      } catch (e) {
        console.error(e)
      } finally {
        setBusy(false)
      }
    },
    [],
  )

  useEffect(() => {
    if (ready) run(query, stage, qid)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, stage])

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    setQid(null)
    run(query, stage, null)
  }

  const pickDemo = (d: DemoQuery) => {
    setQuery(d.query)
    setQid(d.qid)
    run(d.query, stage, d.qid)
  }

  return (
    <div className="mx-auto max-w-[1120px] px-5 py-10">
      <header className="mb-10">
        <h1 className="font-serif text-3xl text-ink">Prism</h1>
        <p className="mt-1 max-w-2xl text-sm text-muted">
          A two-stage hybrid retriever — BM25 + dense → RRF → cross-encoder rerank — running
          fully in your browser over {`12,000`} product records. Toggle a stage; the ranking and the
          nDCG@10 recompute live. No backend.
        </p>
      </header>

      {!ready && (
        <div className="metric mb-6 text-sm text-muted">
          loading on-device model{loadPct > 0 ? ` · ${loadPct}%` : ''} (first load streams ~23 MB from the
          Hugging Face CDN, then caches)
        </div>
      )}

      <form onSubmit={onSubmit} className="mb-4">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="search…"
          className="w-full rounded-md border border-hairline bg-white px-4 py-3 text-lg text-ink outline-none focus:border-accent"
        />
      </form>

      <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
        <StageToggle stage={stage} onChange={setStage} disabled={!ready || busy} />
        <span className="metric text-xs text-muted">{busy ? 'computing…' : `stage: ${stage}`}</span>
      </div>

      <div className="grid grid-cols-1 gap-8 md:grid-cols-12">
        <section className="md:col-span-8">
          <ResultsList rows={out?.results ?? []} stage={stage} />
          {out && qid === null && (
            <p className="metric mt-3 text-xs text-muted">
              custom query — no qrels, so live metrics are shown only for the sample queries below.
            </p>
          )}
          <div className="mt-6">
            <div className="mb-2 text-xs uppercase tracking-wide text-muted">sample queries (judged)</div>
            <div className="flex flex-wrap gap-2">
              {demos.slice(0, 18).map((d) => (
                <button
                  key={d.qid}
                  onClick={() => pickDemo(d)}
                  className={
                    'rounded border px-2 py-1 text-xs transition-colors ' +
                    (qid === d.qid ? 'border-accent text-accent' : 'border-hairline text-muted hover:text-ink')
                  }
                >
                  {d.query}
                </button>
              ))}
            </div>
          </div>
        </section>

        <div className="md:col-span-4">
          <MetricsRail
            metrics={out?.metrics ?? null}
            timings={out?.timings ?? {}}
            backend={backend}
            indexMB={INDEX_MB}
            ready={ready}
          />
        </div>
      </div>

      <footer className="mt-16 border-t border-hairline pt-6 text-xs text-muted">
        <p className="metric">
          dense = binary Hamming + rescore · fusion = RRF k=60 · reranker = ms-marco-MiniLM-L-6-v2 (ONNX,
          Apache-2.0) · metrics recomputed in-browser vs shipped qrels
        </p>
      </footer>
    </div>
  )
}
