import { useEffect, useState } from 'react'
import { api, ApiError } from '../services/api'
import type { BenchmarkEntry, BenchmarkSummary } from '../types'

const W = 560
const fmt = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? '—' : v.toFixed(d))

/** Barres horizontales F1-macro avec intervalle de confiance 95 % (bootstrap). */
function F1Chart({ rows, best }: { rows: BenchmarkEntry[]; best: string }) {
  const lo = Math.max(0, Math.min(...rows.map((r) => r.f1_ci_low)) - 0.05)
  const x = (v: number) => 150 + ((v - lo) / (1 - lo)) * (W - 170)
  const h = 34
  return (
    <svg viewBox={`0 0 ${W} ${rows.length * h + 30}`} className="w-full" role="img" aria-label="F1-macro par modèle">
      {rows.map((r, i) => {
        const y = i * h + 6
        return (
          <g key={r.model}>
            <text x={144} y={y + 15} textAnchor="end" className="fill-slate-700 text-[11px]">
              {r.model}
            </text>
            <rect
              x={150}
              y={y + 3}
              width={x(r.f1_macro) - 150}
              height={18}
              rx={3}
              className={r.model === best ? 'fill-eco-500' : 'fill-slate-300'}
            />
            <line
              x1={x(r.f1_ci_low)}
              x2={x(r.f1_ci_high)}
              y1={y + 12}
              y2={y + 12}
              className="stroke-slate-800"
              strokeWidth={1.5}
            />
            <line x1={x(r.f1_ci_low)} x2={x(r.f1_ci_low)} y1={y + 7} y2={y + 17} className="stroke-slate-800" strokeWidth={1.5} />
            <line
              x1={x(r.f1_ci_high)}
              x2={x(r.f1_ci_high)}
              y1={y + 7}
              y2={y + 17}
              className="stroke-slate-800"
              strokeWidth={1.5}
            />
            <text x={x(r.f1_ci_high) + 6} y={y + 16} className="fill-slate-600 text-[10px]">
              {(r.f1_macro * 100).toFixed(1)}%
            </text>
          </g>
        )
      })}
      <text x={150} y={rows.length * h + 24} className="fill-slate-500 text-[10px]">
        F1-macro (test) — échelle {lo.toFixed(2)} → 1.00 — barres noires : IC 95 % bootstrap
      </text>
    </svg>
  )
}

/** Nuage précision / latence INT8 (taille du point = nb de paramètres). */
function ParetoChart({ rows, budget, recommended }: { rows: BenchmarkEntry[]; budget: number; recommended: string }) {
  const H = 260
  const maxLat = Math.max(budget, ...rows.map((r) => r.latency_int8_ms)) * 1.15
  const minF1 = Math.max(0, Math.min(...rows.map((r) => r.f1_macro)) - 0.05)
  const maxP = Math.max(...rows.map((r) => r.n_params_m))
  const x = (v: number) => 50 + (v / maxLat) * (W - 70)
  const y = (v: number) => H - 30 - ((v - minF1) / (1 - minF1)) * (H - 50)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Compromis précision latence">
      <line x1={50} x2={W - 20} y1={H - 30} y2={H - 30} className="stroke-slate-300" />
      <line x1={50} x2={50} y1={20} y2={H - 30} className="stroke-slate-300" />
      <line x1={x(budget)} x2={x(budget)} y1={20} y2={H - 30} className="stroke-red-400" strokeDasharray="4 4" />
      <text x={x(budget) + 4} y={30} className="fill-red-500 text-[10px]">
        budget {budget} ms
      </text>
      {rows.map((r) => (
        <g key={r.model}>
          <circle
            cx={x(r.latency_int8_ms)}
            cy={y(r.f1_macro)}
            r={6 + 14 * (r.n_params_m / maxP)}
            className={r.model === recommended ? 'fill-eco-500/60 stroke-eco-700' : 'fill-slate-400/40 stroke-slate-500'}
          />
          <text x={x(r.latency_int8_ms) + 10} y={y(r.f1_macro) - 10} className="fill-slate-700 text-[10px]">
            {r.model} ({r.n_params_m.toFixed(1)}M)
          </text>
        </g>
      ))}
      <text x={W / 2} y={H - 8} textAnchor="middle" className="fill-slate-500 text-[10px]">
        Latence CPU ONNX INT8 (ms, batch 1)
      </text>
      <text x={14} y={H / 2} transform={`rotate(-90 14 ${H / 2})`} textAnchor="middle" className="fill-slate-500 text-[10px]">
        F1-macro
      </text>
    </svg>
  )
}

export default function BenchmarkView() {
  const [data, setData] = useState<BenchmarkSummary | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .benchmark()
      .then(setData)
      .catch((e) => setError(e instanceof ApiError ? e.message : 'Erreur inattendue.'))
  }, [])

  if (error) return <div className="card p-5 text-sm text-slate-600">{error}</div>
  if (!data) return <div className="card p-5 text-sm text-slate-500">Chargement du benchmark…</div>

  const rows = data.results
  return (
    <div className="space-y-6">
      <section className="card p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
          <h2 className="text-lg font-semibold">Benchmark des architectures</h2>
          <p className="text-sm text-slate-500">
            {rows.length} modèles · même split, seed et budget ({data.epochs_budget ?? '?'} époques) · {data.n_test} images de
            test
          </p>
        </div>
        <p className="text-sm text-slate-600 mb-4">
          Meilleur F1 : <b className="font-mono">{data.best_model}</b> · Recommandé en production (latence INT8 ≤{' '}
          {data.latency_budget_ms} ms) : <b className="font-mono text-eco-700">{data.recommended_model}</b>
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm tabular-nums">
            <thead className="text-xs text-slate-500 border-b border-slate-200">
              <tr className="[&>th]:py-2 [&>th]:px-2 [&>th]:text-right [&>th:first-child]:text-left">
                <th>Modèle</th>
                <th>Params</th>
                <th>F1-macro [IC 95 %]</th>
                <th>Acc.</th>
                <th>Top-2</th>
                <th>F1 INT8</th>
                <th>Lat. FP32 / INT8</th>
                <th>Taille FP32 / FP16 / INT8</th>
                <th>McNemar p</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr
                  key={r.model}
                  className={`border-b border-slate-100 [&>td]:py-2 [&>td]:px-2 [&>td]:text-right ${r.model === data.best_model ? 'bg-eco-50' : ''}`}
                >
                  <td className="!text-left font-mono">
                    {r.model}
                    {r.model === data.best_model && (
                      <span className="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-eco-600 text-white">meilleur</span>
                    )}
                    {r.model === data.recommended_model && r.model !== data.best_model && (
                      <span className="ml-2 text-[10px] px-1.5 py-0.5 rounded bg-sky-600 text-white">recommandé</span>
                    )}
                  </td>
                  <td>{fmt(r.n_params_m)}M</td>
                  <td>
                    <b>{(r.f1_macro * 100).toFixed(1)}</b>{' '}
                    <span className="text-slate-500">
                      [{(r.f1_ci_low * 100).toFixed(1)}–{(r.f1_ci_high * 100).toFixed(1)}]
                    </span>
                  </td>
                  <td>{(r.accuracy * 100).toFixed(1)}</td>
                  <td>{(r.top2_accuracy * 100).toFixed(1)}</td>
                  <td>{(r.f1_macro_int8 * 100).toFixed(1)}</td>
                  <td>
                    {fmt(r.latency_fp32_ms)} / <b>{fmt(r.latency_int8_ms)}</b> ms
                  </td>
                  <td>
                    {fmt(r.size_fp32_mb, 0)} / {fmt(r.size_fp16_mb, 0)} / <b>{fmt(r.size_int8_mb, 0)}</b> Mo
                  </td>
                  <td className={r.significantly_worse ? 'text-red-600 font-semibold' : ''}>
                    {r.mcnemar_p_vs_best === null
                      ? 'réf.'
                      : r.mcnemar_p_vs_best < 0.001
                        ? '<0.001'
                        : r.mcnemar_p_vs_best.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-slate-500 mt-2">
          McNemar : test apparié contre le meilleur modèle sur les mêmes images de test ; p &lt; 0.05 (rouge) = significativement
          moins bon. INT8 : quantification{' '}
          {rows[0]?.quantization === 'static_qdq' ? 'statique QDQ calibrée sur la validation' : 'dynamique'}.
        </p>
      </section>
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="card p-5">
          <h3 className="font-semibold mb-2">F1-macro et intervalle de confiance</h3>
          <F1Chart rows={rows} best={data.best_model} />
        </section>
        <section className="card p-5">
          <h3 className="font-semibold mb-2">Compromis précision / latence</h3>
          <ParetoChart rows={rows} budget={data.latency_budget_ms} recommended={data.recommended_model} />
        </section>
      </div>
    </div>
  )
}
