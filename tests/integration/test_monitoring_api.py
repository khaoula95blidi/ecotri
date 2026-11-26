"""Tests du monitoring : détection de dérive (KS), métriques Prometheus, endpoints associés."""

from __future__ import annotations

import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageEnhance

from backend.app.drift import DriftDetector
from backend.app.main import app, get_service
from tests.integration.test_api import FakeService
from src.utils.image_stats import FEATURES, compute_image_stats, ks_2samp

RNG = np.random.default_rng(0)


def _reference(n: int = 300) -> dict:
    feats = {f: RNG.normal(0.5, 0.05, n).tolist() for f in FEATURES}
    return {
        "features": feats,
        "confidence": RNG.uniform(0.7, 1.0, n).tolist(),
        "class_distribution": {"plastic": 0.5, "paper": 0.5},
    }


def test_ks_detects_shift_and_not_identity():
    a = RNG.normal(0, 1, 400)
    assert ks_2samp(a, RNG.normal(1.0, 1, 100))[1] < 1e-6
    assert ks_2samp(a, RNG.normal(0, 1, 100))[1] > 0.01


def test_image_stats_sensitive_to_darkening():
    img = Image.fromarray(RNG.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    s, dark = compute_image_stats(img), compute_image_stats(ImageEnhance.Brightness(img).enhance(0.3))
    assert set(s) == set(FEATURES)
    assert dark["brightness"] < s["brightness"] * 0.5
    assert np.isclose(s["aspect_ratio"], 160 / 120)


def test_drift_detector_no_drift_then_drift():
    ref = _reference()
    det = DriftDetector(ref, window=60, min_samples=30)
    for _ in range(60):  # même distribution
        det.update({f: RNG.normal(0.5, 0.05) for f in FEATURES}, RNG.uniform(0.7, 1.0), "plastic")
    r = det.report()
    assert r["enabled"] and not any(t["drift"] for t in r["features"].values())
    for _ in range(60):  # luminosité effondrée
        det.update(
            {**{f: RNG.normal(0.5, 0.05) for f in FEATURES}, "brightness": RNG.normal(0.2, 0.05)},
            RNG.uniform(0.7, 1.0),
            "plastic",
        )
    r = det.report()
    assert r["features"]["brightness"]["drift"] and r["drift_detected"]
    assert r["prediction_tvd"] == 0.5  # 100 % plastic vs 50/50


def test_drift_detector_waits_for_min_samples_and_handles_no_reference():
    det = DriftDetector(_reference(), min_samples=30)
    det.update({f: 0.0 for f in FEATURES}, 0.1, "paper")
    assert det.report()["features"]["brightness"]["ks_statistic"] is None
    assert DriftDetector(None).report()["enabled"] is False


def _client_with(tmp_path, monkeypatch, benchmark: dict | None = None):
    from backend.app import main as m

    monkeypatch.setattr(m.settings, "model_dir", tmp_path)
    if benchmark:
        (tmp_path / "benchmark_summary.json").write_text(json.dumps(benchmark))
    c = TestClient(app)
    c.__enter__()
    app.state.service = FakeService()
    app.state.drift = DriftDetector(_reference(), min_samples=5)
    app.dependency_overrides[get_service] = lambda: app.state.service
    return c


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


def test_metrics_endpoint_exposes_prometheus_metrics(tmp_path, monkeypatch):
    c = _client_with(tmp_path, monkeypatch)
    try:
        for _ in range(6):
            c.post("/predict", files={"file": ("a.png", _png(), "image/png")})
        r = c.get("/metrics")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        body = r.text
        assert 'ecotri_predictions_total{predicted_class="plastic"}' in body
        assert "ecotri_inference_duration_seconds_bucket" in body
        assert 'ecotri_drift_ks_statistic{feature="brightness"}' in body
        assert 'ecotri_http_requests_total{endpoint="/predict",method="POST",status="200"}' in body
        drift = c.get("/monitoring/drift").json()
        assert drift["enabled"] and drift["window_size"] >= 6
        assert c.get("/monitoring/stats").json()["drift"]["enabled"] is True
    finally:
        app.dependency_overrides.clear()
        c.__exit__(None, None, None)


def test_benchmark_endpoint(tmp_path, monkeypatch):
    entry = {
        "model": "convnext_tiny",
        "n_params_m": 27.8,
        "accuracy": 0.95,
        "f1_macro": 0.94,
        "f1_ci_low": 0.92,
        "f1_ci_high": 0.96,
        "f1_weighted": 0.95,
        "top2_accuracy": 0.99,
        "f1_macro_int8": 0.94,
        "size_fp32_mb": 111.0,
        "size_fp16_mb": 55.6,
        "size_int8_mb": 28.5,
        "latency_fp32_ms": 104.0,
        "latency_int8_ms": 69.0,
        "quantization": "static_qdq",
        "train_time_min": 30.0,
        "best_epoch": 8,
        "mlflow_run_id": "abc",
        "mcnemar_p_vs_best": None,
        "significantly_worse": False,
    }
    summary = {
        "best_model": "convnext_tiny",
        "recommended_model": "convnext_tiny",
        "latency_budget_ms": 100,
        "n_test": 2000,
        "epochs_budget": 10,
        "results": [entry],
    }
    c = _client_with(tmp_path, monkeypatch, summary)
    try:
        r = c.get("/model/benchmark")
        assert r.status_code == 200 and r.json()["results"][0]["model"] == "convnext_tiny"
    finally:
        app.dependency_overrides.clear()
        c.__exit__(None, None, None)


def test_benchmark_endpoint_404_when_absent(tmp_path, monkeypatch):
    c = _client_with(tmp_path, monkeypatch)
    try:
        assert c.get("/model/benchmark").status_code == 404
    finally:
        app.dependency_overrides.clear()
        c.__exit__(None, None, None)
