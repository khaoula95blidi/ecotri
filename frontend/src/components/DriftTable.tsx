import { FEATURE_LABELS_FR, type DriftReport } from '../types'

/** Détail du test KS par descripteur (fenêtre glissante vs référence du train). */
export default function DriftTable({ drift }: { drift: DriftReport | null }) {
  if (!drift) return null
  if (!drift.enabled) {
    return (
      <p className="text-sm text-slate-500">Référence absente (models/reference_stats.json) : détection de dérive désactivée.</p>
    )
  }
  const rows = Object.entries({
    ...drift.features,
    ...(drift.confidence ? { confidence: drift.confidence } : {}),
  })
  const waiting = drift.window_size < drift.min_samples
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2 mb-2">
        <span
          className={`px-2 py-0.5 rounded-full text-xs font-semibold ${
            waiting ? 'bg-slate-200 text-slate-700' : drift.drift_detected ? 'bg-red-600 text-white' : 'bg-eco-600 text-white'
          }`}
        >
          {waiting
            ? `Collecte ${drift.window_size}/${drift.min_samples}`
            : drift.drift_detected
              ? '⚠ Dérive détectée'
              : '✓ Pas de dérive'}
        </span>
        <span className="text-xs text-slate-500">
          Test KS · fenêtre {drift.window_size} · α = {drift.alpha} (Bonferroni {(drift.alpha / rows.length).toPrecision(2)} /
          test)
          {drift.prediction_tvd !== null && <> · TVD classes = {drift.prediction_tvd.toFixed(2)}</>}
        </span>
      </div>
      <table className="w-full text-xs tabular-nums">
        <thead className="text-slate-500">
          <tr className="[&>th]:text-right [&>th]:py-1 [&>th:first-child]:text-left">
            <th>Descripteur</th>
            <th>Moy. actuelle</th>
            <th>Moy. réf.</th>
            <th>KS</th>
            <th>p-value</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {rows.map(([k, t]) => (
            <tr key={k} className="border-t border-slate-100 [&>td]:text-right [&>td]:py-1">
              <td className="!text-left">{FEATURE_LABELS_FR[k] ?? k}</td>
              <td>{t.current_mean?.toFixed(3) ?? '—'}</td>
              <td>{t.reference_mean?.toFixed(3) ?? '—'}</td>
              <td>{t.ks_statistic?.toFixed(3) ?? '—'}</td>
              <td>{t.p_value === null ? '—' : t.p_value < 1e-4 ? '<1e-4' : t.p_value.toFixed(4)}</td>
              <td>{t.ks_statistic === null ? '' : t.drift ? '🔴' : '🟢'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
