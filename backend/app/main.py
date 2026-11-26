"""API REST EcoTri — FastAPI asynchrone.

Lancer (depuis la racine du repo) :
    uvicorn backend.app.main:app --reload --port 8000
Docs : http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.app.config import settings
from src.utils.common import load_json
from src.utils.image_stats import compute_image_stats
from backend.app import metrics as prom
from backend.app import model_loader
from backend.app.detection import DetectionService
from backend.app.drift import DriftDetector
from backend.app.inference import InvalidImageError, ModelService, read_image
from backend.app.logging_utils import PredictionLogger, setup_logging
from backend.app.monitoring import PredictionMonitor
from backend.app.schemas import (
    BenchmarkSummary,
    DetectionResponse,
    DriftReport,
    ErrorResponse,
    ExplainResponse,
    HealthResponse,
    ModelMetadata,
    MonitoringStats,
    PredictionResponse,
    ReloadResponse,
)

setup_logging(settings.log_level, settings.log_json)
logger = logging.getLogger("ecotri.api")
START_TIME = time.time()
monitor = PredictionMonitor()
pred_log = PredictionLogger(settings.prediction_log, settings.env)


def load_models(app: FastAPI) -> None:
    """Charge classifieur + détecteur (dossier local ou registre MLflow) et la référence de dérive.

    Chaque modèle est optionnel : une absence dégrade l'API (/health "degraded", endpoint 503)
    sans l'empêcher de démarrer.
    """
    cls_dir = None
    try:
        cls_dir = model_loader.classifier_dir(settings)
        app.state.service = ModelService(cls_dir, settings.onnx_file, settings.checkpoint_file, settings.enable_gradcam)
    except Exception as e:
        logger.error("Classifieur non chargé : %s", e)
        app.state.service = None
    app.state.detector = None
    if settings.enable_detection:
        try:
            app.state.detector = DetectionService(
                model_loader.detector_dir(settings), settings.detection_conf, settings.detection_iou
            )
        except Exception as e:
            logger.warning("Détecteur non chargé : %s", e)
    ref = (cls_dir or settings.model_dir) / "reference_stats.json"
    app.state.drift = DriftDetector.from_file(ref, window=settings.drift_window, alpha=settings.drift_alpha)
    s, d = app.state.service, app.state.detector
    prom.MODEL_INFO.info(
        {
            "env": settings.env,
            "source": settings.model_source,
            "version": s.version if s else "none",
            "architecture": s.metadata.get("architecture", "?") if s else "none",
            "file": s.model_file if s else "none",
            "detector_version": d.version if d else "none",
            "drift_reference": str(app.state.drift.has_reference),
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models(app)
    yield


app = FastAPI(
    title="EcoTri API — Tri intelligent des déchets",
    description=(
        "Classification de 12 catégories de déchets (CNN / ONNX Runtime INT8), explicabilité Grad-CAM, "
        "détection multi-objets YOLO, benchmark multi-architectures, logging structuré des prédictions "
        "et monitoring Prometheus avec détection de dérive. Modèles servis depuis le MLflow Model Registry "
        "(alias staging / production) ou depuis le dossier local versionné par DVC."
    ),
    version="3.0.0",
    root_path=settings.root_path,
    lifespan=lifespan,
    openapi_tags=[
        {"name": "Inférence", "description": "Classification (12 classes) et explicabilité Grad-CAM"},
        {"name": "Détection", "description": "Détection multi-objets YOLO (ONNX Runtime)"},
        {"name": "Modèle", "description": "Métadonnées, benchmark"},
        {"name": "Monitoring", "description": "Santé, statistiques, dérive, métriques Prometheus"},
        {"name": "Admin", "description": "Rechargement des modèles après promotion / rollback"},
    ],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Process-Time-Ms",
        "X-Inference-Time-Ms",
        "X-Predicted-Class",
        "X-Confidence",
        "X-Bin",
        "X-Request-ID",
    ],
)


@app.middleware("http")
async def timing_and_metrics(request: Request, call_next):
    request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - t0
    response.headers["X-Process-Time-Ms"] = f"{elapsed * 1000:.2f}"
    response.headers["X-Request-ID"] = request.state.request_id
    route = request.scope.get("route")
    endpoint = getattr(route, "path", "unmatched")  # gabarit de route -> cardinalité bornée
    if endpoint != "/metrics":
        prom.HTTP_REQUESTS.labels(request.method, endpoint, str(response.status_code)).inc()
        prom.HTTP_LATENCY.labels(request.method, endpoint).observe(elapsed)
        if endpoint not in ("/health",):
            logger.info(
                "%s %s -> %s",
                request.method,
                endpoint,
                response.status_code,
                extra={
                    "request_id": request.state.request_id,
                    "endpoint": endpoint,
                    "status": response.status_code,
                    "duration_ms": round(elapsed * 1000, 2),
                    "env": settings.env,
                },
            )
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
        raise HTTPException(413, f"Image > {settings.max_upload_mb} Mo.")
    try:
        return await run_in_threadpool(read_image, data)
    except InvalidImageError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e


# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health(request: Request) -> HealthResponse:
    s: Optional[ModelService] = getattr(request.app.state, "service", None)
    d: Optional[DetectionService] = getattr(request.app.state, "detector", None)
    return HealthResponse(
        status="ok" if s else "degraded",
        env=settings.env,
        model_source=settings.model_source,
        model_loaded=s is not None,
        model_version=s.version if s else None,
        model_file=s.model_file if s else None,
        detector_loaded=d is not None,
        detector_version=d.version if d else None,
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
    rid = request.state.request_id
    try:
        result = await run_in_threadpool(service.predict, img, settings.top_k)
        features = await run_in_threadpool(compute_image_stats, img)
    except Exception as e:
        monitor.record_error()
        prom.PREDICTION_ERRORS.inc()
        logger.exception("Erreur d'inférence", extra={"request_id": rid})
        pred_log.log("error", request_id=rid, endpoint="/predict", error=type(e).__name__, filename=file.filename)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Erreur interne d'inférence.") from e
    label, conf = result["predicted_class"], result["confidence"]
    monitor.record(label, conf, result["inference_time_ms"])
    get_drift(request).update(features, conf, label)
    pred_log.log(
        "prediction",
        request_id=rid,
        endpoint="/predict",
        model_version=result["model_version"],
        predicted_class=label,
        confidence=round(conf, 5),
        top_k=[{"label": t["label"], "p": round(t["probability"], 4)} for t in result["top_k"][:3]],
        latency_ms=result["inference_time_ms"],
        features={k: round(v, 5) for k, v in features.items()},
        image_size=list(img.size),
    )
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


def get_detector(request: Request) -> DetectionService:
    det = getattr(request.app.state, "detector", None)
    if det is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Détecteur YOLO non chargé.")
    return det


DetectorDep = Annotated[DetectionService, Depends(get_detector)]


@app.post("/detect", response_model=DetectionResponse, responses=ERRORS, tags=["Détection"])
async def detect(
    request: Request,
    detector: DetectorDep,
    file: UploadFile = File(..., description="Image (jpg/png/webp) pouvant contenir plusieurs déchets"),
    conf: Optional[float] = Query(None, ge=0.01, le=0.99, description="Seuil de confiance (défaut du modèle)"),
) -> DetectionResponse:
    """Détecte et localise chaque déchet de l'image (YOLO) et indique son bac de tri."""
    img = await _load_upload(file)
    rid = request.state.request_id
    try:
        result = await run_in_threadpool(detector.detect, img, conf)
    except Exception as e:
        prom.PREDICTION_ERRORS.inc()
        logger.exception("Erreur de détection", extra={"request_id": rid})
        pred_log.log("error", request_id=rid, endpoint="/detect", error=type(e).__name__, filename=file.filename)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Erreur interne de détection.") from e
    prom.DETECTION_LATENCY.observe(result["inference_time_ms"] / 1000)
    prom.OBJECTS_PER_IMAGE.observe(result["count"])
    for d in result["detections"]:
        prom.DETECTIONS.labels(d["label"]).inc()
    pred_log.log(
        "prediction",
        request_id=rid,
        endpoint="/detect",
        model_version=result["model_version"],
        count=result["count"],
        detections=[{"label": d["label"], "confidence": d["confidence"]} for d in result["detections"]],
        latency_ms=result["inference_time_ms"],
        image_size=[result["image_width"], result["image_height"]],
    )
    return DetectionResponse(filename=file.filename, **result)


@app.post(
    "/admin/reload",
    response_model=ReloadResponse,
    responses={401: {"model": ErrorResponse, "description": "Jeton invalide"}},
    tags=["Admin"],
)
async def admin_reload(request: Request, x_admin_token: Optional[str] = Header(None)) -> ReloadResponse:
    """Recharge les modèles (nouvel alias du registre après promotion ou rollback). Protégé par X-Admin-Token."""
    if not settings.admin_token or x_admin_token != settings.admin_token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Jeton d'administration invalide.")
    try:
        await run_in_threadpool(load_models, request.app)
        prom.MODEL_RELOADS.labels("success").inc()
    except Exception as e:
        prom.MODEL_RELOADS.labels("error").inc()
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Rechargement impossible : {e}") from e
    s, d = request.app.state.service, request.app.state.detector
    logger.info("Modèles rechargés : classifieur=%s détecteur=%s", s and s.version, d and d.version)
    return ReloadResponse(
        classifier_version=s.version if s else None,
        detector_version=d.version if d else None,
        model_source=settings.model_source,
        alias=settings.model_alias if settings.model_source == "mlflow" else None,
    )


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
