import type { Backend } from '../engine/encode'

interface Props {
  metrics: { 'ndcg@10': number; 'mrr@10': number; 'recall@10': number; 'recall@50': number } | null
  timings: Record<string, number>
  backend: Backend | null
  indexMB: number
  ready: boolean
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between py-2 border-b border-hairline">
      <span className="text-sm text-muted">{label}</span>
      <span key={value} className="metric tick text-lg text-ink">{value}</span>
    </div>
  )
}

const fmt = (v: number | undefined, d = 3) => (v === undefined ? '—' : v.toFixed(d))
const ms = (v: number | undefined) => (v === undefined ? '—' : `${v.toFixed(0)} ms`)

export function MetricsRail({ metrics, timings, backend, indexMB, ready }: Props) {
  return (
    <aside className="w-full">
      <div className="mb-4">
        <span
          className={
            'metric inline-flex items-center gap-2 rounded border px-2 py-1 text-xs ' +
            (backend === 'webgpu'
              ? 'border-accent text-accent'
              : 'border-hairline text-muted')
          }
        >
          <span className={'h-1.5 w-1.5 rounded-full ' + (ready ? 'bg-accent' : 'bg-muted')} />
          on-device · {backend ? backend.toUpperCase() : '…'}
        </span>
      </div>

      <div className="mb-6">
        <div className="text-xs uppercase tracking-wide text-muted mb-1">quality (live vs qrels)</div>
        <Metric label="nDCG@10" value={metrics ? fmt(metrics['ndcg@10']) : '—'} />
        <Metric label="MRR@10" value={metrics ? fmt(metrics['mrr@10']) : '—'} />
        <Metric label="Recall@10" value={metrics ? fmt(metrics['recall@10']) : '—'} />
        <Metric label="Recall@50" value={metrics ? fmt(metrics['recall@50']) : '—'} />
      </div>

      <div>
        <div className="text-xs uppercase tracking-wide text-muted mb-1">latency (this query)</div>
        <div className="metric text-sm leading-6 text-ink">
          index {indexMB.toFixed(2)} MB<br />
          encode {ms(timings.encode)}<br />
          dense {ms(timings.dense)}<br />
          {timings.bm25 !== undefined && <>bm25 {ms(timings.bm25)}<br /></>}
          {timings.rrf !== undefined && <>rrf {ms(timings.rrf)}<br /></>}
          {timings.rerank !== undefined && <>rerank {ms(timings.rerank)}</>}
        </div>
      </div>
    </aside>
  )
}
