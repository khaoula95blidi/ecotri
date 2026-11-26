"""Schémas Pydantic stricts pour toutes les réponses de l'API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class ClassProbability(StrictModel):
    label: str = Field(..., examples=["plastic"])
    probability: float = Field(..., ge=0.0, le=1.0)
    bin: str = Field(..., description="Bac de tri recommandé", examples=["Bac jaune (emballages)"])


class PredictionResponse(StrictModel):
    filename: str | None
    predicted_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bin: str
    top_k: list[ClassProbability]
    inference_time_ms: float = Field(..., description="Temps d'inférence côté serveur (ONNX Runtime)")
    model_version: str


class HealthResponse(StrictModel):
    status: str = Field(..., examples=["ok", "degraded"])
    env: str = Field("dev", description="dev | staging | prod")
    model_source: str = Field("local", description="local (dvc pull) ou mlflow (Model Registry)")
    model_loaded: bool
    model_version: str | None
    model_file: str | None
    detector_loaded: bool = False
    detector_version: str | None = None
    gpu_available: bool
    gradcam_available: bool
    uptime_s: float


class DetectionBox(StrictModel):
    label: str = Field(..., examples=["plastic"])
    confidence: float = Field(..., ge=0.0, le=1.0)
    bin: str = Field(..., description="Bac de tri recommandé")
    box: list[float] = Field(..., min_length=4, max_length=4, description="[x0, y0, x1, y1] en pixels")
    box_normalized: list[float] = Field(..., min_length=4, max_length=4, description="[x0, y0, x1, y1] dans [0,1]")


class DetectionResponse(StrictModel):
    filename: str | None
    image_width: int
    image_height: int
    count: int = Field(..., description="Nombre d'objets détectés")
    detections: list[DetectionBox]
    bins_summary: dict[str, int] = Field(..., description="Nombre d'objets par bac de tri")
    inference_time_ms: float
    model_version: str


class ReloadResponse(StrictModel):
    classifier_version: str | None
    detector_version: str | None
    model_source: str
    alias: str | None


class ModelMetadata(StrictModel):
    name: str
    architecture: str
    n_params: int
    classes: list[str]
    bins: dict[str, str]
    img_size: int
    version: str
    mlflow_run_id: str | None = None
    trained_at: str | None = None
    runtime: str
    metrics: dict[str, float]


class ExplainResponse(StrictModel):
    predicted_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bin: str
    bbox: list[float] | None = Field(
        None, min_length=4, max_length=4, description="[x0, y0, x1, y1] normalisés, repère du crop carré"
    )
    cam: list[list[float]] = Field(..., description="Carte Grad-CAM (grille N x N, valeurs [0,1])")
    crop_fraction: float = Field(..., description="Fraction du côté court conservée par le center-crop")
    inference_time_ms: float


class DriftTest(StrictModel):
    ks_statistic: float | None
    p_value: float | None
    drift: bool
    current_mean: float | None
    reference_mean: float | None


class DriftReport(StrictModel):
    enabled: bool = Field(..., description="False si models/reference_stats.json est absent")
    window_size: int
    min_samples: int
    alpha: float
    features: dict[str, DriftTest] = Field(..., description="Test KS par descripteur d'image")
    confidence: DriftTest | None = Field(None, description="Test KS sur la confiance (réf. = validation)")
    prediction_tvd: float | None
    drift_detected: bool


class BenchmarkEntry(StrictModel):
    model: str
    n_params_m: float
    accuracy: float
    f1_macro: float
    f1_ci_low: float
    f1_ci_high: float
    f1_weighted: float
    top2_accuracy: float
    f1_macro_int8: float
    size_fp32_mb: float
    size_fp16_mb: float | None
    size_int8_mb: float
    latency_fp32_ms: float
    latency_int8_ms: float
    quantization: str | None = None
    train_time_min: float | None
    best_epoch: int | None
    mlflow_run_id: str | None
    mcnemar_p_vs_best: float | None
    significantly_worse: bool


class BenchmarkSummary(StrictModel):
    best_model: str
    recommended_model: str
    latency_budget_ms: float
    n_test: int
    epochs_budget: int | None
    results: list[BenchmarkEntry]


class MonitoringStats(StrictModel):
    total_predictions: int
    errors: int
    window_size: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    mean_confidence: float | None
    low_confidence_rate: float | None
    class_distribution: dict[str, float]
    distribution_shift: float | None = Field(
        None, description="Distance de variation totale vs distribution du train (0 = identique, 1 = disjointe)"
    )
    drift: DriftReport | None = None


class ErrorResponse(StrictModel):
    detail: str
