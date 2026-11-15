"""API REST EcoTri — FastAPI asynchrone.

Lancer (depuis la racine du repo) :
    uvicorn backend.app.main:app --reload --port 8000
Docs : http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.app.config import settings
from src.utils.common import load_json
from src.utils.image_stats import compute_image_stats
from backend.app import metrics as prom
from backend.app.drift import DriftDetector
from backend.app.inference import InvalidImageError, ModelService, read_image
from backend.app.monitoring import PredictionMonitor
from backend.app.schemas import (
    BenchmarkSummary,
    DriftReport,
    ErrorResponse,
    ExplainResponse,
    HealthResponse,
    ModelMetadata,
    MonitoringStats,
    PredictionResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ecotri.api")
START_TIME = time.time()
monitor = PredictionMonitor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.service = ModelService(
            settings.model_dir, settings.onnx_file, settings.checkpoint_file, settings.enable_gradcam
        )
    except Exception as e:  # l'API démarre quand même -> /health "degraded", /predict 503
        logger.error("Modèle non chargé : %s", e)
        app.state.service = None
    app.state.drift = DriftDetector.from_file(
        settings.model_dir / "reference_stats.json", window=settings.drift_window, alpha=settings.drift_alpha
    )
    s = app.state.service
    prom.MODEL_INFO.info(
        {
            "version": s.version if s else "none",
            "architecture": s.metadata.get("architecture", "?") if s else "none",
            "file": s.model_file if s else "none",
            "drift_reference": str(app.state.drift.has_reference),
        }
    )
    yield


app = FastAPI(
    title="EcoTri API — Tri intelligent des déchets",
    description=(
        "Classification de 12 catégories de déchets (CNN / ONNX Runtime INT8), explicabilité Grad-CAM, "
        "benchmark multi-architectures et monitoring Prometheus avec détection de dérive."
    ),
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Process-Time-Ms", "X-Inference-Time-Ms", "X-Predicted-Class", "X-Confidence", "X-Bin"],
)


@app.middleware("http")
async def timing_and_metrics(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - t0
    response.headers["X-Process-Time-Ms"] = f"{elapsed * 1000:.2f}"
    route = request.scope.get("route")
    endpoint = getattr(route, "path", "unmatched")  # gabarit de route -> cardinalité bornée
    if endpoint != "/metrics":
        prom.HTTP_REQUESTS.labels(request.method, endpoint, str(response.status_code)).inc()
        prom.HTTP_LATENCY.labels(request.method, endpoint).observe(elapsed)
    return response


def get_drift(request: Request) -> DriftDetector:
    drift = getattr(request.app.state, "drift", None)
    return drift if drift is not None else DriftDetector(None)


# --------------------------------------------------------------------------- #
def get_service(request: Request) -> ModelService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Modèle non chargé. Réessayez plus tard.")
    return service


ServiceDep = Annotated[ModelService, Depends(get_service)]
ERRORS = {
    400: {"model": ErrorResponse, "description": "Fichier invalide (pas une image)"},
    413: {"model": ErrorResponse, "description": "Fichier trop volumineux"},
    503: {"model": ErrorResponse, "description": "Modèle non disponible"},
}


async def _load_upload(file: UploadFile):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Type non supporté : {file.content_type}. Image attendue.")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Image > {settings.max_upload_mb} Mo.")
    try:
        return await run_in_threadpool(read_image, data)
    except InvalidImageError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e


# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health(request: Request) -> HealthResponse:
    s: Optional[ModelService] = getattr(request.app.state, "service", None)
    return HealthResponse(
        status="ok" if s else "degraded",
        model_loaded=s is not None,
        model_version=s.version if s else None,
        model_file=s.model_file if s else None,
        gpu_available=s.gpu_available if s else False,
        gradcam_available=s.gradcam_available if s else False,
        uptime_s=round(time.time() - START_TIME, 1),
    )


@app.get("/model/metadata", response_model=ModelMetadata, responses={503: ERRORS[503]}, tags=["Modèle"])
async def model_metadata(service: ServiceDep) -> ModelMetadata:
    m = service.metadata
    return ModelMetadata(
        name=m["name"],
        architecture=m["architecture"],
        n_params=m["n_params"],
        classes=m["classes"],
        bins=m.get("bins", {}),
        img_size=m["img_size"],
        version=service.version,
        mlflow_run_id=m.get("mlflow_run_id"),
        trained_at=m.get("trained_at"),
        runtime=f"onnxruntime ({service.model_file})",
        metrics=m.get("metrics", {}),
    )


@app.post("/predict", response_model=PredictionResponse, responses=ERRORS, tags=["Inférence"])
async def predict(
    request: Request, service: ServiceDep, file: UploadFile = File(..., description="Image (jpg/png/webp)")
):
    img = await _load_upload(file)
    try:
        result = await run_in_threadpool(service.predict, img, settings.top_k)
        features = await run_in_threadpool(compute_image_stats, img)
    except Exception as e:
        monitor.record_error()
        prom.PREDICTION_ERRORS.inc()
        logger.exception("Erreur d'inférence")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Erreur interne d'inférence.") from e
    label, conf = result["predicted_class"], result["confidence"]
    monitor.record(label, conf, result["inference_time_ms"])
    get_drift(request).update(features, conf, label)
    prom.PREDICTIONS.labels(label).inc()
    prom.INFERENCE_LATENCY.observe(result["inference_time_ms"] / 1000)
    prom.CONFIDENCE.observe(conf)
    if conf < 0.5:
        prom.LOW_CONFIDENCE.inc()
    return PredictionResponse(filename=file.filename, **result)


@app.post(
    "/predict/visualize",
    responses={**ERRORS, 200: {"content": {"image/png": {}}, "description": "Image + carte Grad-CAM"}},
    response_class=Response,
    tags=["Inférence"],
)
async def predict_visualize(service: ServiceDep, file: UploadFile = File(...)):
    img = await _load_upload(file)
    try:
        png, info = await run_in_threadpool(service.visualize, img)
    except RuntimeError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
    return Response(
        content=png,
        media_type="image/png",
        headers={
            "X-Predicted-Class": info["label"],
            "X-Confidence": f"{info['confidence']:.4f}",
            "X-Bin": info["bin"].encode("ascii", "ignore").decode(),
            "X-Inference-Time-Ms": f"{info['ms']:.2f}",
        },
    )


@app.post("/predict/explain", response_model=ExplainResponse, responses=ERRORS, tags=["Inférence"])
async def predict_explain(service: ServiceDep, file: UploadFile = File(...)) -> ExplainResponse:
    """Carte Grad-CAM brute + boîte englobante (JSON) pour un rendu interactif côté client (canvas)."""
    img = await _load_upload(file)
    try:
        result = await run_in_threadpool(service.explain, img)
    except RuntimeError as e:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(e)) from e
    return ExplainResponse(**result)


@app.get("/monitoring/stats", response_model=MonitoringStats, tags=["Monitoring"])
async def monitoring_stats(request: Request) -> MonitoringStats:
    """Statistiques glissantes des dernières prédictions (latences, confiance, dérive de distribution)."""
    s: Optional[ModelService] = getattr(request.app.state, "service", None)
    reference = s.metadata.get("train_distribution") if s else None
    return MonitoringStats(**monitor.stats(reference), drift=DriftReport(**get_drift(request).report()))


@app.get("/monitoring/drift", response_model=DriftReport, tags=["Monitoring"])
async def monitoring_drift(request: Request) -> DriftReport:
    """Rapport de dérive : KS par descripteur d'image + confiance, TVD des classes prédites."""
    return DriftReport(**get_drift(request).report())


@app.get("/metrics", tags=["Monitoring"], response_class=Response)
async def metrics(request: Request) -> Response:
    """Métriques au format Prometheus (scrapées toutes les 5 s par le service prometheus)."""
    prom.export_drift(get_drift(request).report())
    return Response(generate_latest(prom.REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get(
    "/model/benchmark",
    response_model=BenchmarkSummary,
    responses={404: {"model": ErrorResponse, "description": "Benchmark absent"}},
    tags=["Modèle"],
)
async def model_benchmark() -> BenchmarkSummary:
    """Résultats du benchmark multi-architectures (models/benchmark_summary.json)."""
    path = settings.model_dir / "benchmark_summary.json"
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Benchmark non disponible : lancer `dvc repro benchmark`.")
    return BenchmarkSummary(**load_json(path))
