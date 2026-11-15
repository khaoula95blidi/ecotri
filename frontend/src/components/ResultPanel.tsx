import { useState } from 'react'
import { binColor, labelFr, pct, type AnalysisResult, type ExplainResponse } from '../types'
import BoundingBoxCanvas from './BoundingBoxCanvas'
import ProbabilityBars from './ProbabilityBars'

interface Props {
  result: AnalysisResult | null
  previewUrl: string | null
  explanation: ExplainResponse | null
  loading: boolean
  error: string | null
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-slate-50 ring-1 ring-slate-200 p-2 text-center">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="font-semibold tabular-nums">{value}</p>
    </div>
  )
}

export default function ResultPanel({ result, previewUrl, explanation, loading, error }: Props) {
  const [view, setView] = useState<'original' | 'gradcam'>('gradcam')

  if (!previewUrl) {
    return (
      <div className="h-full min-h-64 flex flex-col items-center justify-center text-center text-slate-400">
        <p className="text-5xl">♻️</p>
        <p className="mt-2">Choisissez une image, un exemple ou utilisez la webcam.</p>
      </div>
    )
  }

  // Pas d'explication disponible (ex. flux webcam continu) -> image originale
  const effectiveView = explanation ? view : 'original'
  const toggle = (active: boolean) => (active ? 'bg-eco-600 text-white' : '')

  return (
    <div className="space-y-5">
      {/* Image originale / explication (canvas : heatmap + boîte englobante) */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <h3 className="font-semibold text-slate-700">Image analysée</h3>
          <div className="inline-flex rounded-lg ring-1 ring-slate-200 p-0.5 text-sm" role="group" aria-label="Mode d'affichage">
            <button
              type="button"
              className={`px-3 py-1 rounded-md ${toggle(effectiveView === 'original')}`}
              onClick={() => setView('original')}
            >
              Originale
            </button>
            <button
              type="button"
              disabled={!explanation}
              className={`px-3 py-1 rounded-md disabled:opacity-40 ${toggle(effectiveView === 'gradcam')}`}
              onClick={() => setView('gradcam')}
            >
              Grad-CAM + boîte
            </button>
          </div>
        </div>
        <div className="relative">
          {effectiveView === 'gradcam' && explanation ? (
            <BoundingBoxCanvas imageUrl={previewUrl} explanation={explanation} />
          ) : (
            <div className="rounded-xl overflow-hidden bg-slate-100 aspect-square">
              <img src={previewUrl} alt="Image analysée" className="w-full h-full object-contain" />
            </div>
          )}
          {loading && (
            <div className="absolute inset-0 bg-white/60 flex items-center justify-center rounded-xl">
              <div className="w-10 h-10 border-4 border-eco-500 border-t-transparent rounded-full animate-spin" />
            </div>
          )}
        </div>
      </div>

      {error && <div className="rounded-lg bg-red-50 text-red-700 text-sm p-3 ring-1 ring-red-200">{error}</div>}

      {result && (
        <>
          {/* Verdict */}
          <div className="rounded-xl p-4 ring-1 ring-slate-200 bg-slate-50">
            <p className="text-sm text-slate-500">Catégorie détectée</p>
            <div className="flex flex-wrap items-baseline gap-3">
              <p className="text-2xl font-bold">{labelFr(result.prediction.predicted_class)}</p>
              <p className="text-lg font-semibold text-eco-700">{pct(result.prediction.confidence)}</p>
            </div>
            <span className={`inline-block mt-2 px-3 py-1 rounded-full text-sm font-semibold ${binColor(result.prediction.bin)}`}>
              ♻ {result.prediction.bin}
            </span>
            {result.prediction.confidence < 0.5 && (
              <p className="text-xs text-amber-700 mt-2">⚠ Confiance faible : vérifiez manuellement le tri.</p>
            )}
          </div>

          <ProbabilityBars items={result.prediction.top_k} />

          {/* Latences */}
          <div className="grid grid-cols-3 gap-2">
            <Stat label="Inférence ONNX" value={`${result.latency.inferenceMs.toFixed(1)} ms`} />
            <Stat label="Serveur (total)" value={`${(result.latency.serverTotalMs ?? 0).toFixed(1)} ms`} />
            <Stat label="Client (aller-retour)" value={`${result.latency.clientMs.toFixed(0)} ms`} />
          </div>
          {explanation && (
            <p className="text-xs text-slate-500">Grad-CAM (PyTorch) : {explanation.inference_time_ms.toFixed(0)} ms</p>
          )}
        </>
      )}
    </div>
  )
}
