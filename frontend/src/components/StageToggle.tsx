import type { Stage } from '../engine'

const STAGES: { key: Stage; label: string }[] = [
  { key: 'dense', label: 'dense' },
  { key: 'hybrid', label: '+BM25 · RRF' },
  { key: 'rerank', label: '+rerank' },
]

export function StageToggle({
  stage,
  onChange,
  disabled,
}: {
  stage: Stage
  onChange: (s: Stage) => void
  disabled?: boolean
}) {
  return (
    <div className="inline-flex rounded-md border border-hairline bg-white p-1" role="tablist" aria-label="retrieval stage">
      {STAGES.map((s) => {
        const active = s.key === stage
        return (
          <button
            key={s.key}
            role="tab"
            aria-selected={active}
            disabled={disabled}
            onClick={() => onChange(s.key)}
            className={
              'metric px-3 py-1.5 text-sm rounded transition-colors disabled:opacity-40 ' +
              (active ? 'bg-accent text-white' : 'text-muted hover:text-ink')
            }
          >
            {s.label}
          </button>
        )
      })}
    </div>
  )
}
