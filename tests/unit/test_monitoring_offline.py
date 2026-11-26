"""Tests du monitoring hors-ligne : journal JSONL, rapport Evidently, rapport markdown, webhook CT."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.logging_utils import PredictionLogger
from src.utils.image_stats import FEATURES

RNG = np.random.default_rng(0)


def _write_log(path, n, brightness_mu):
    lg = PredictionLogger(path, env="test")
    for _ in range(n):
        feats = {f: float(RNG.normal(0.5, 0.05)) for f in FEATURES}
        feats["brightness"] = float(RNG.normal(brightness_mu, 0.05))
        lg.log("prediction", endpoint="/predict", predicted_class="plastic", confidence=0.9, features=feats)
    lg.log("error", endpoint="/predict", error="X")
    return lg


def test_prediction_logger_writes_jsonl(tmp_path):
    p = tmp_path / "logs" / "p.jsonl"
    _write_log(p, 3, 0.5)
    lines = [json.loads(line) for line in p.read_text().splitlines()]
    assert len(lines) == 4 and lines[0]["event"] == "prediction" and lines[0]["env"] == "test"
    assert set(lines[0]["features"]) == set(FEATURES) and lines[-1]["event"] == "error"


def test_prediction_logger_disabled_without_path():
    lg = PredictionLogger(None)
    assert not lg.enabled
    lg.log("prediction", x=1)  # ne lève rien


@pytest.fixture
def reference(tmp_path, monkeypatch):
    from src.monitoring import drift_report

    ref = {
        "features": {f: RNG.normal(0.5, 0.05, 400).tolist() for f in FEATURES},
        "confidence": RNG.uniform(0.85, 0.95, 400).tolist(),
        "class_distribution": {"plastic": 1.0},
    }
    models = tmp_path / "models"
    models.mkdir()
    (models / "reference_stats.json").write_text(json.dumps(ref))
    monkeypatch.setattr(drift_report, "MODELS_DIR", models)
    monkeypatch.setattr(drift_report, "OUT_DIR", tmp_path / "reports")
    monkeypatch.setattr(drift_report, "ROOT", tmp_path)
    return drift_report


def test_evidently_report_detects_brightness_drift(tmp_path, reference):
    pytest.importorskip("evidently")
    log = tmp_path / "drift.jsonl"
    _write_log(log, 120, 0.15)
    res = reference.run_drift_report(log, window=500, min_samples=50)
    assert res["status"] == "ok" and res["n_current"] == 120
    assert res["columns"]["brightness"] < 0.01
    assert (tmp_path / "reports" / "drift_report.html").exists()


def test_evidently_report_no_drift_and_not_enough_data(tmp_path, reference):
    pytest.importorskip("evidently")
    log = tmp_path / "ok.jsonl"
    _write_log(log, 150, 0.5)
    res = reference.run_drift_report(log, window=500, min_samples=50)
    assert res["drift_detected"] is False and res["columns"]["brightness"] > 0.001
    assert reference.run_drift_report(log, window=10, min_samples=50)["status"] == "not_enough_data"


def test_monitoring_markdown_report_builds_without_services():
    from src.monitoring.report import build_report

    md = build_report(api=None, prometheus=None)
    assert md.startswith("# Rapport de monitoring") and "Procédure de réentraînement" in md


def test_ct_webhook_filters_and_debounces(monkeypatch):
    pytest.importorskip("prefect")
    from src.pipelines import webhook

    calls = []
    monkeypatch.setattr(webhook, "trigger", lambda reason: calls.append(reason) or "run-1")
    webhook.state.update(last_trigger=0.0, triggers=0)
    c = TestClient(webhook.app)
    resolved = {"status": "resolved", "alerts": [{"status": "resolved", "labels": {"alertname": "InputDataDrift"}}]}
    assert c.post("/alertmanager", json=resolved).json()["triggered"] is False
    other = {"status": "firing", "alerts": [{"status": "firing", "labels": {"alertname": "BackendDown"}}]}
    assert c.post("/alertmanager", json=other).json()["triggered"] is False
    drift = {"status": "firing", "alerts": [{"status": "firing", "labels": {"alertname": "InputDataDrift"}}]}
    assert c.post("/alertmanager", json=drift).json()["triggered"] is True
    assert c.post("/alertmanager", json=drift).json()["reason"] == "délai de garde actif"
    assert calls == ["drift:InputDataDrift"] and c.get("/health").json()["triggers"] == 1
