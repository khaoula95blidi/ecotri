"""Métriques Prometheus exposées sur GET /metrics (scrapées par Prometheus, affichées dans Grafana)."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, Info

REGISTRY = CollectorRegistry()

HTTP_REQUESTS = Counter(
    "ecotri_http_requests_total", "Requêtes HTTP", ["method", "endpoint", "status"], registry=REGISTRY
)
HTTP_LATENCY = Histogram(
    "ecotri_http_request_duration_seconds",
    "Durée des requêtes HTTP",
    ["method", "endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
    registry=REGISTRY,
)
PREDICTIONS = Counter("ecotri_predictions_total", "Prédictions par classe", ["predicted_class"], registry=REGISTRY)
PREDICTION_ERRORS = Counter("ecotri_prediction_errors_total", "Erreurs d'inférence", registry=REGISTRY)
INFERENCE_LATENCY = Histogram(
    "ecotri_inference_duration_seconds",
    "Durée d'inférence du modèle (ONNX Runtime)",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1),
    registry=REGISTRY,
)
CONFIDENCE = Histogram(
    "ecotri_prediction_confidence",
    "Confiance de la classe prédite",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
    registry=REGISTRY,
)
LOW_CONFIDENCE = Counter("ecotri_low_confidence_total", "Prédictions avec confiance < 0.5", registry=REGISTRY)
INPUT_FEATURE = Gauge(
    "ecotri_input_feature_window_mean", "Moyenne glissante d'un descripteur d'image", ["feature"], registry=REGISTRY
)
DRIFT_KS = Gauge("ecotri_drift_ks_statistic", "Statistique KS vs référence (train)", ["feature"], registry=REGISTRY)
DRIFT_PVALUE = Gauge("ecotri_drift_p_value", "p-value du test KS vs référence", ["feature"], registry=REGISTRY)
DRIFT_FLAG = Gauge("ecotri_drift_detected", "1 si dérive détectée (p < alpha)", ["feature"], registry=REGISTRY)
PREDICTION_TVD = Gauge(
    "ecotri_prediction_drift_tvd", "Distance de variation totale classes prédites vs train", registry=REGISTRY
)
DRIFT_WINDOW = Gauge("ecotri_drift_window_size", "Nb de requêtes dans la fenêtre de dérive", registry=REGISTRY)
MODEL_INFO = Info("ecotri_model", "Modèle servi", registry=REGISTRY)
DETECTIONS = Counter("ecotri_detections_total", "Objets détectés par classe (YOLO)", ["label"], registry=REGISTRY)
DETECTION_LATENCY = Histogram(
    "ecotri_detection_duration_seconds",
    "Durée d'inférence du détecteur YOLO (ONNX Runtime)",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2),
    registry=REGISTRY,
)
OBJECTS_PER_IMAGE = Histogram(
    "ecotri_detection_objects_per_image",
    "Nombre d'objets détectés par image",
    buckets=(0, 1, 2, 3, 5, 8, 13, 20, 50),
    registry=REGISTRY,
)
MODEL_RELOADS = Counter("ecotri_model_reloads_total", "Rechargements de modèle", ["status"], registry=REGISTRY)


def export_drift(report: dict) -> None:
    """Pousse le rapport de dérive dans les jauges Prometheus."""
    DRIFT_WINDOW.set(report.get("window_size", 0))
    items = dict(report.get("features", {}))
    if report.get("confidence"):
        items["confidence"] = report["confidence"]
    for name, r in items.items():
        if r.get("ks_statistic") is None:
            continue
        DRIFT_KS.labels(name).set(r["ks_statistic"])
        DRIFT_PVALUE.labels(name).set(r["p_value"])
        DRIFT_FLAG.labels(name).set(1 if r["drift"] else 0)
        if r.get("current_mean") is not None:
            INPUT_FEATURE.labels(name).set(r["current_mean"])
    if report.get("prediction_tvd") is not None:
        PREDICTION_TVD.set(report["prediction_tvd"])
