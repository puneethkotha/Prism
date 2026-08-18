import type { ResultRow, Stage } from '../engine'

function Delta({ from, to }: { from: number | null; to: number }) {
  if (from === null) return <span className="metric text-xs text-muted">new</span>
  const d = from - to
  if (d === 0) return <span className="metric text-xs text-muted">·</span>
  const up = d > 0
  return (
    <span className={'metric text-xs ' + (up ? 'text-accent' : 'text-muted')}>
      {up ? '▲' : '▼'}{Math.abs(d)}
    </span>
  )
}

export function ResultsList({ rows, stage }: { rows: ResultRow[]; stage: Stage }) {
  if (rows.length === 0) return null
  return (
    <ol className="divide-y divide-hairline border-t border-hairline">
      {rows.map((r) => (
        <li key={r.id} className="result-row group flex items-start gap-4 py-3 hover:bg-white">
          <span className="metric w-6 shrink-0 text-right text-muted">{r.rank}</span>
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2">
              <span className="truncate text-ink">{r.title}</span>
              {stage !== 'dense' && <Delta from={r.denseRank} to={r.rank} />}
            </div>
            <div className="metric mt-0.5 text-xs text-muted opacity-0 transition-opacity group-hover:opacity-100">
              {r.denseRank !== null && <>dense #{r.denseRank} · </>}
              {r.bm25Rank !== null && <>bm25 #{r.bm25Rank} · </>}
              {r.rrfScore !== null && <>rrf {r.rrfScore.toFixed(4)}</>}
              {r.ceScore !== null && <> · ce {r.ceScore.toFixed(1)}</>}
            </div>
          </div>
          <span className="metric shrink-0 text-xs text-muted">{r.asin}</span>
        </li>
      ))}
    </ol>
  )
}
