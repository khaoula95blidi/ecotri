import { useCallback, useEffect, useRef, useState } from 'react'
import BenchmarkView from './components/BenchmarkView'
import DetectionView from './components/DetectionView'
import Dropzone from './components/Dropzone'
import Gallery from './components/Gallery'
import MonitoringPanel from './components/MonitoringPanel'
import ResultPanel from './components/ResultPanel'
import Webcam from './components/Webcam'
import { useBackendStatus } from './hooks/useBackendStatus'
import { api, ApiError } from './services/api'
import { pct, type AnalysisResult, type DetectionResult, type ExplainResponse, type MonitoringStats } from './types'

type View = 'analyse' | 'mlops'
type Mode = 'classify' | 'detect'
type Tab = 'upload' | 'gallery' | 'webcam'
// Liens outils : en local (ports 8080 / 5173) -> services docker ; en production -> sous-chemin Caddy
const LOCAL = ['8080', '5173'].includes(window.location.port)
const GRAFANA_URL = LOCAL ? 'http://localhost:3000' : '/grafana/'
const PROMETHEUS_URL = LOCAL ? 'http://localhost:9090' : null
const SWAGGER_URL = LOCAL ? 'http://localhost:8000/docs' : '/api/docs'
const BASE_DOMAIN = window.location.hostname.replace(/^staging\./, '')
const MLFLOW_URL = LOCAL ? 'http://localhost:5000' : `https://mlflow.${BASE_DOMAIN}`
const PREFECT_URL = LOCAL ? 'http://localhost:4200' : `https://prefect.${BASE_DOMAIN}`

const TABS: { id: Tab; label: string }[] = [
  { id: 'upload', label: '📁 Importer' },
  { id: 'gallery', label: '🖼 Exemples' },
  { id: 'webcam', label: '🎥 Webcam' },
]

export default function App() {
  const { health, metadata } = useBackendStatus()
  const [view, setView] = useState<View>('analyse')
  const [tab, setTab] = useState<Tab>('upload')
  const [mode, setMode] = useState<Mode>('classify')
  const [result, setResult] = useState<AnalysisResult | null>(null)
  const [detection, setDetection] = useState<DetectionResult | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null)
  const [monitoring, setMonitoring] = useState<MonitoringStats | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const busy = useRef(false)

  const refreshMonitoring = useCallback(() => {
    api
      .monitoring()
      .then(setMonitoring)
      .catch(() => setMonitoring(null))
  }, [])

  useEffect(() => {
    refreshMonitoring()
    const id = setInterval(refreshMonitoring, 10_000)
    return () => clearInterval(id)
  }, [refreshMonitoring])

  // Remplace une URL blob en libérant l'ancienne (évite les fuites mémoire)
  const swapUrl = (setter: typeof setPreviewUrl, url: string | null) =>
    setter((old) => {
      if (old) URL.revokeObjectURL(old)
      return url
    })

  const analyze = useCallback(
    async (file: File, live = false) => {
      if (live && busy.current) return // on saute les frames si une requête est en cours
      busy.current = true
      swapUrl(setPreviewUrl, URL.createObjectURL(file))
      setExplanation(null)
      setLoading(true)
      setError(null)

      if (mode === 'detect') {
        try {
          setDetection(await api.detect(file, file.name))
        } catch (e) {
          setDetection(null)
          setError(e instanceof ApiError ? e.message : 'Erreur inattendue.')
        } finally {
          setLoading(false)
          busy.current = false
        }
        return
      }

      if (!live && health?.gradcam_available) {
        api
          .explain(file, file.name)
          .then(setExplanation)
          .catch(() => setExplanation(null))
      }

      try {
        setResult(await api.predict(file, file.name))
      } catch (e) {
        setResult(null)
        setError(e instanceof ApiError ? e.message : 'Erreur inattendue.')
      } finally {
        setLoading(false)
        busy.current = false
        refreshMonitoring()
      }
    },
    [health?.gradcam_available, refreshMonitoring, mode],
  )

  const switchMode = (m: Mode) => {
    setMode(m)
    setError(null)
    setResult(null)
    setDetection(null)
    setExplanation(null)
    swapUrl(setPreviewUrl, null)
  }

  return (
    <>
      <header className="bg-eco-900 text-white">
        <div className="max-w-6xl mx-auto px-4 py-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="text-3xl">♻️</span>
            <div>
              <h1 className="text-xl font-bold leading-tight">EcoTri</h1>
              <p className="text-eco-100 text-sm">Tri intelligent des déchets par vision artificielle</p>
            </div>
          </div>
          <nav className="flex gap-1 bg-white/10 rounded-lg p-1 text-sm" aria-label="Vues">
            {(
              [
                ['analyse', '🔍 Analyse'],
                ['mlops', '📊 Modèles & MLOps'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setView(id)}
                className={`px-3 py-1 rounded-md ${view === id ? 'bg-white text-eco-900 font-semibold' : 'hover:bg-white/10'}`}
              >
                {label}
              </button>
            ))}
          </nav>
          <div className="flex items-center gap-2 text-sm">
            <span
              className={`w-2.5 h-2.5 rounded-full ${!health ? 'bg-red-500' : health.status === 'ok' ? 'bg-green-400' : 'bg-amber-400'}`}
            />
            <span>{!health ? 'API hors ligne' : health.status === 'ok' ? 'API en ligne' : 'API dégradée'}</span>
            {health?.env && <span className="px-2 py-0.5 rounded bg-white/20 uppercase text-xs font-semibold">{health.env}</span>}
            {health?.model_version && <span className="px-2 py-0.5 rounded bg-white/10">modèle v{health.model_version}</span>}
            {health?.detector_loaded && <span className="px-2 py-0.5 rounded bg-white/10">YOLO v{health.detector_version}</span>}
            {health && <span className="px-2 py-0.5 rounded bg-white/10">{health.gpu_available ? 'GPU' : 'CPU'}</span>}
          </div>
        </div>
      </header>

      {view === 'mlops' && (
        <main className="max-w-6xl mx-auto px-4 py-6 space-y-6">
          <BenchmarkView />
          <section className="card p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-semibold">Monitoring de production & dérive</h2>
              <div className="flex gap-2 text-sm">
                <a className="btn-secondary !py-1" href={GRAFANA_URL} target="_blank" rel="noreferrer">
                  Grafana ↗
                </a>
                {PROMETHEUS_URL && (
                  <a className="btn-secondary !py-1" href={PROMETHEUS_URL} target="_blank" rel="noreferrer">
                    Prometheus ↗
                  </a>
                )}
                <a className="btn-secondary !py-1" href={SWAGGER_URL} target="_blank" rel="noreferrer">
                  Swagger ↗
                </a>
                <a className="btn-secondary !py-1" href={MLFLOW_URL} target="_blank" rel="noreferrer">
                  MLflow ↗
                </a>
                <a className="btn-secondary !py-1" href={PREFECT_URL} target="_blank" rel="noreferrer">
                  Prefect ↗
                </a>
              </div>
            </div>
            <MonitoringPanel stats={monitoring} detailed />
            <p className="text-xs text-slate-500">
              Démo : <code className="bg-slate-100 px-1 rounded">python scripts/simulate_drift.py</code> envoie des images
              normales puis assombries et floues → les tests KS passent au rouge et les alertes Prometheus se déclenchent.
            </p>
          </section>
        </main>
      )}

      {view === 'analyse' && (
        <main className="max-w-6xl mx-auto px-4 py-6 grid gap-6 lg:grid-cols-2">
          {/* Sources d'images */}
          <section className="card p-5 space-y-4">
            <div className="flex gap-1 p-1 bg-eco-50 rounded-xl" role="radiogroup" aria-label="Type d'analyse">
              {(
                [
                  ['classify', '🏷 Classification (1 objet)'],
                  ['detect', '🎯 Détection YOLO (multi-objets)'],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  role="radio"
                  aria-checked={mode === id}
                  disabled={id === 'detect' && !health?.detector_loaded}
                  title={id === 'detect' && !health?.detector_loaded ? 'Détecteur non chargé' : undefined}
                  onClick={() => switchMode(id)}
                  className={`flex-1 py-2 rounded-lg text-sm font-medium transition disabled:opacity-40 ${
                    mode === id ? 'bg-eco-600 text-white shadow' : 'text-eco-900 hover:bg-white'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <nav className="flex gap-1 p-1 bg-slate-100 rounded-xl" aria-label="Source de l'image">
              {TABS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTab(t.id)}
                  className={`flex-1 py-2 rounded-lg text-sm font-medium transition ${
                    tab === t.id ? 'bg-white shadow text-eco-700' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </nav>

            {tab === 'upload' && <Dropzone onFile={(f) => analyze(f)} />}
            {tab === 'gallery' && <Gallery classes={metadata?.classes ?? []} onFile={(f) => analyze(f)} />}
            {tab === 'webcam' && <Webcam onFrame={analyze} />}

            {metadata && (
              <div className="border-t border-slate-100 pt-4">
                <h2 className="font-semibold text-slate-700 mb-2">Modèle en production</h2>
                <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
                  <dt className="text-slate-500">Architecture</dt>
                  <dd className="font-mono">{metadata.architecture}</dd>
                  <dt className="text-slate-500">Paramètres</dt>
                  <dd>{(metadata.n_params / 1e6).toFixed(1)} M</dd>
                  <dt className="text-slate-500">Runtime</dt>
                  <dd className="font-mono text-xs">{metadata.runtime}</dd>
                  <dt className="text-slate-500">Classes</dt>
                  <dd>{metadata.classes.length}</dd>
                  {metadata.metrics.test_f1_macro !== undefined && (
                    <>
                      <dt className="text-slate-500">F1-macro (test)</dt>
                      <dd>{pct(metadata.metrics.test_f1_macro)}</dd>
                    </>
                  )}
                  {metadata.metrics.onnx_int8_latency_ms !== undefined && (
                    <>
                      <dt className="text-slate-500">Latence INT8 / FP32</dt>
                      <dd>
                        {metadata.metrics.onnx_int8_latency_ms.toFixed(1)} / {metadata.metrics.onnx_fp32_latency_ms?.toFixed(1)}{' '}
                        ms
                      </dd>
                    </>
                  )}
                </dl>
              </div>
            )}

            <MonitoringPanel stats={monitoring} />
          </section>

          {/* Résultats */}
          <section className="card p-5">
            {mode === 'detect' ? (
              <DetectionView result={detection} previewUrl={previewUrl} loading={loading} error={error} />
            ) : (
              <ResultPanel result={result} previewUrl={previewUrl} explanation={explanation} loading={loading} error={error} />
            )}
          </section>
        </main>
      )}

      <footer className="text-center text-xs text-slate-400 pb-6">
        EcoTri · FastAPI + ONNX Runtime + YOLO + React · DVC · MLflow · Prefect · Prometheus/Grafana · Evidently · Projet MLOps
        2026–2027
      </footer>
    </>
  )
}
