import { classColor, labelFr, pct, type MonitoringStats } from '../types'
import DriftTable from './DriftTable'

function Kpi({ label, value, warn = false }: { label: string; value: string; warn?: boolean }) {
  return (
    <div className={`rounded-lg p-2 ring-1 ${warn ? 'bg-amber-50 ring-amber-200' : 'bg-slate-50 ring-slate-200'}`}>
      <p className="text-xs text-slate-500">{label}</p>
      <p className="font-semibold tabular-nums">{value}</p>
    </div>
  )
}

/** Monitoring de production : latences, confiance, dérive de distribution + graphique des classes prédites. */
export default function MonitoringPanel({ stats, detailed = false }: { stats: MonitoringStats | null; detailed?: boolean }) {
  if (!stats) return null
  const dist = Object.entries(stats.class_distribution)
  const fmt = (v: number | null, unit = '') => (v === null ? '—' : `${v.toFixed(1)}${unit}`)

  return (
    <div className="border-t border-slate-100 pt-4 space-y-3">
      <div className="flex items-baseline justify-between">
        <h2 className="font-semibold text-slate-700">Monitoring</h2>
        <span className="text-xs text-slate-500">
          {stats.total_predictions} prédictions · fenêtre {stats.window_size}
        </span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center">
        <Kpi label="Latence p50" value={fmt(stats.latency_p50_ms, ' ms')} />
        <Kpi label="Latence p95" value={fmt(stats.latency_p95_ms, ' ms')} />
        <Kpi
          label="Confiance < 50 %"
          value={stats.low_confidence_rate === null ? '—' : pct(stats.low_confidence_rate, 0)}
          warn={(stats.low_confidence_rate ?? 0) > 0.3}
        />
        <Kpi
          label="Dérive données"
          value={
            !stats.drift?.enabled
              ? '—'
              : stats.drift.window_size < stats.drift.min_samples
                ? '…'
                : stats.drift.drift_detected
                  ? 'OUI'
                  : 'non'
          }
          warn={!!stats.drift?.drift_detected}
        />
      </div>
      {detailed && <DriftTable drift={stats.drift} />}
      {dist.length > 0 && (
        <div>
          <p className="text-xs text-slate-500 mb-1">Distribution des classes prédites</p>
          <div className="space-y-1">
            {dist.map(([cls, v]) => (
              <div key={cls} className="flex items-center gap-2 text-xs">
                <span className="w-28 truncate">{labelFr(cls)}</span>
                <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                  <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{
                      width: `${v * 100}%`,
                      background: classColor(cls),
                    }}
                  />
                </div>
                <span className="w-10 text-right tabular-nums">{pct(v, 0)}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
