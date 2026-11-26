import type {
  AnalysisResult,
  BenchmarkSummary,
  DetectionResponse,
  DetectionResult,
  ExplainResponse,
  HealthResponse,
  ModelMetadata,
  MonitoringStats,
  PredictionResponse,
} from '../types'

/** Toutes les requêtes passent par /api (proxy Vite en dev, Nginx en prod). */
const BASE = '/api'

export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, init)
  } catch {
    throw new ApiError(0, 'API injoignable. Vérifiez que le backend tourne (port 8000).')
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      /* corps non JSON */
    }
    throw new ApiError(res.status, `Erreur ${res.status} : ${detail}`)
  }
  return res
}

function form(file: Blob, filename: string): FormData {
  const fd = new FormData()
  fd.append('file', file, filename)
  return fd
}

export const api = {
  async health(): Promise<HealthResponse> {
    return (await request('/health')).json()
  },

  async metadata(): Promise<ModelMetadata> {
    return (await request('/model/metadata')).json()
  },

  async predict(file: Blob, filename = 'image.jpg'): Promise<AnalysisResult> {
    const t0 = performance.now()
    const res = await request('/predict', { method: 'POST', body: form(file, filename) })
    const prediction: PredictionResponse = await res.json()
    const total = res.headers.get('X-Process-Time-Ms')
    return {
      prediction,
      latency: {
        clientMs: performance.now() - t0,
        serverTotalMs: total ? Number(total) : null,
        inferenceMs: prediction.inference_time_ms,
      },
    }
  },

  /** Détection multi-objets YOLO : boîtes, classes, bacs (seuil bas, filtré côté client). */
  async detect(file: Blob, filename = 'image.jpg', conf = 0.1): Promise<DetectionResult> {
    const t0 = performance.now()
    const res = await request(`/detect?conf=${conf}`, { method: 'POST', body: form(file, filename) })
    const detection: DetectionResponse = await res.json()
    const total = res.headers.get('X-Process-Time-Ms')
    return {
      detection,
      latency: {
        clientMs: performance.now() - t0,
        serverTotalMs: total ? Number(total) : null,
        inferenceMs: detection.inference_time_ms,
      },
    }
  },

  /** Carte Grad-CAM brute + bbox, rendues côté client dans un canvas. */
  async explain(file: Blob, filename = 'image.jpg'): Promise<ExplainResponse> {
    return (await request('/predict/explain', { method: 'POST', body: form(file, filename) })).json()
  },

  async benchmark(): Promise<BenchmarkSummary> {
    return (await request('/model/benchmark')).json()
  },

  async monitoring(): Promise<MonitoringStats> {
    return (await request('/monitoring/stats')).json()
  },

  /** PNG annoté rendu par le serveur (heatmap + boîte). */
  async visualize(file: Blob, filename = 'image.jpg'): Promise<{ url: string; ms: number }> {
    const res = await request('/predict/visualize', { method: 'POST', body: form(file, filename) })
    return {
      url: URL.createObjectURL(await res.blob()),
      ms: Number(res.headers.get('X-Inference-Time-Ms') ?? 0),
    }
  },
}
