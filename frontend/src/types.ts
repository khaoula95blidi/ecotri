export interface ClassProbability {
  label: string
  probability: number
  bin: string
}

export interface PredictionResponse {
  filename: string | null
  predicted_class: string
  confidence: number
  bin: string
  top_k: ClassProbability[]
  inference_time_ms: number
  model_version: string
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  model_loaded: boolean
  model_version: string | null
  model_file: string | null
  gpu_available: boolean
  gradcam_available: boolean
  uptime_s: number
}

export interface ModelMetadata {
  name: string
  architecture: string
  n_params: number
  classes: string[]
  bins: Record<string, string>
  img_size: number
  version: string
  runtime: string
  metrics: Record<string, number>
}

export interface ExplainResponse {
  predicted_class: string
  confidence: number
  bin: string
  bbox: [number, number, number, number] | null
  cam: number[][]
  crop_fraction: number
  inference_time_ms: number
}

export interface DriftTest {
  ks_statistic: number | null
  p_value: number | null
  drift: boolean
  current_mean: number | null
  reference_mean: number | null
}

export interface DriftReport {
  enabled: boolean
  window_size: number
  min_samples: number
  alpha: number
  features: Record<string, DriftTest>
  confidence: DriftTest | null
  prediction_tvd: number | null
  drift_detected: boolean
}

export interface BenchmarkEntry {
  model: string
  n_params_m: number
  accuracy: number
  f1_macro: number
  f1_ci_low: number
  f1_ci_high: number
  f1_weighted: number
  top2_accuracy: number
  f1_macro_int8: number
  size_fp32_mb: number
  size_fp16_mb: number | null
  size_int8_mb: number
  latency_fp32_ms: number
  latency_int8_ms: number
  quantization: string | null
  train_time_min: number | null
  best_epoch: number | null
  mlflow_run_id: string | null
  mcnemar_p_vs_best: number | null
  significantly_worse: boolean
}

export interface BenchmarkSummary {
  best_model: string
  recommended_model: string
  latency_budget_ms: number
  n_test: number
  epochs_budget: number | null
  results: BenchmarkEntry[]
}

export interface MonitoringStats {
  total_predictions: number
  errors: number
  window_size: number
  latency_p50_ms: number | null
  latency_p95_ms: number | null
  mean_confidence: number | null
  low_confidence_rate: number | null
  class_distribution: Record<string, number>
  distribution_shift: number | null
  drift: DriftReport | null
}

/** Latences : client (aller-retour HTTP complet) et serveur. */
export interface Latency {
  clientMs: number
  serverTotalMs: number | null
  inferenceMs: number
}

export interface AnalysisResult {
  prediction: PredictionResponse
  latency: Latency
}

export const CLASS_LABELS_FR: Record<string, string> = {
  battery: 'Pile / batterie',
  biological: 'Biodéchet',
  'brown-glass': 'Verre brun',
  cardboard: 'Carton',
  clothes: 'Vêtements',
  'green-glass': 'Verre vert',
  metal: 'Métal',
  paper: 'Papier',
  plastic: 'Plastique',
  shoes: 'Chaussures',
  trash: 'Déchet résiduel',
  'white-glass': 'Verre blanc',
}

export const labelFr = (cls: string): string => CLASS_LABELS_FR[cls] ?? cls

/** Couleur Tailwind par bac de tri. */
export function binColor(bin: string): string {
  if (bin.includes('jaune')) return 'bg-yellow-400 text-yellow-950'
  if (bin.includes('papier')) return 'bg-sky-500 text-white'
  if (bin.includes('verre')) return 'bg-emerald-600 text-white'
  if (bin.includes('Compost')) return 'bg-amber-700 text-white'
  if (bin.includes('textile')) return 'bg-violet-500 text-white'
  if (bin.includes('piles')) return 'bg-red-600 text-white'
  return 'bg-slate-600 text-white'
}

export const pct = (p: number, digits = 1): string => `${(p * 100).toFixed(digits)}%`

/** Couleur distincte par classe (boîtes englobantes, graphiques). */
export const CLASS_COLORS: Record<string, string> = {
  battery: '#dc2626',
  biological: '#92400e',
  'brown-glass': '#a16207',
  cardboard: '#c2410c',
  clothes: '#7c3aed',
  'green-glass': '#15803d',
  metal: '#475569',
  paper: '#0284c7',
  plastic: '#ca8a04',
  shoes: '#db2777',
  trash: '#1f2937',
  'white-glass': '#0d9488',
}

export const classColor = (cls: string): string => CLASS_COLORS[cls] ?? '#22a35a'

export const FEATURE_LABELS_FR: Record<string, string> = {
  brightness: 'Luminosité',
  contrast: 'Contraste',
  saturation: 'Saturation',
  sharpness: 'Netteté',
  aspect_ratio: 'Ratio largeur/hauteur',
  confidence: 'Confiance du modèle',
}
