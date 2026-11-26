"""Tests d'intégration : détection YOLO (ONNX Runtime réel), rechargement admin, payloads, latence, logs,
et chargement des modèles depuis le MLflow Model Registry (alias)."""

from __future__ import annotations

import io
import json
import time

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto, helper
from PIL import Image

from backend.app.config import Settings
from backend.app.detection import DetectionService
from backend.app.main import app, get_service, pred_log
from tests.integration.test_api import FakeService
from tests.integration.test_inference_onnx import model_dir as classifier_dir  # noqa: F401  (fixture)

DET_CLASSES = ["plastic", "metal", "glass"]


def _tiny_detector(path, n: int = 20) -> None:
    """Graphe ONNX qui renvoie toujours 2 boîtes (classe 0 et 1) : out = const + 0 * mean(images)."""
    nc = len(DET_CLASSES)
    const = np.zeros((1, 4 + nc, n), np.float32)
    const[0, :4, 0], const[0, 4 + 0, 0] = [320, 320, 200, 100], 0.9
    const[0, :4, 1], const[0, 4 + 1, 1] = [100, 200, 50, 50], 0.7
    const[0, :4, 2], const[0, 4 + 2, 2] = [500, 500, 30, 30], 0.1  # sous le seuil
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["images"], ["m"], axes=[1, 2, 3], keepdims=0),
            helper.make_node("Mul", ["m", "zero"], ["z"]),
            helper.make_node("Add", ["C", "z"], ["output0"]),
        ],
        "tinydet",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, n])],
        initializer=[
            helper.make_tensor("C", TensorProto.FLOAT, const.shape, const.flatten()),
            helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0]),
        ],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, path)


@pytest.fixture
def detector_dir(tmp_path):
    d = tmp_path / "detection"
    d.mkdir()
    _tiny_detector(d / "model.onnx")
    meta = {"classes": DET_CLASSES, "bins": {"plastic": "Bac jaune (emballages)"}, "imgsz": 640, "version": "det-1"}
    (d / "metadata.json").write_text(json.dumps(meta))
    return d


def _png(size=(640, 640), color=(100, 150, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(detector_dir):
    with TestClient(app) as c:
        app.state.service = FakeService()
        app.state.detector = DetectionService(detector_dir)
        app.dependency_overrides[get_service] = lambda: app.state.service
        yield c
    app.dependency_overrides.clear()


# ------------------------------------------------------------------ détection
def test_detection_service_scales_boxes(detector_dir):
    out = DetectionService(detector_dir).detect(Image.new("RGB", (1280, 1280)))
    assert out["count"] == 2 and out["model_version"] == "det-1"
    first = out["detections"][0]
    assert first["label"] == "plastic" and first["bin"] == "Bac jaune (emballages)"
    assert first["box"] == pytest.approx([440.0, 540.0, 840.0, 740.0])  # x2 (ratio 0.5)
    assert first["box_normalized"] == pytest.approx([0.3438, 0.4219, 0.6562, 0.5781], abs=1e-3)
    assert out["bins_summary"]["Bac jaune (emballages)"] == 1


def test_detect_endpoint(client):
    r = client.post("/detect", files={"file": ("scene.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2 and body["filename"] == "scene.png"
    assert {d["label"] for d in body["detections"]} == {"plastic", "metal"}
    assert r.headers["X-Request-ID"]


def test_detect_confidence_threshold_query(client):
    body = client.post("/detect?conf=0.8", files={"file": ("s.png", _png(), "image/png")}).json()
    assert body["count"] == 1
    assert client.post("/detect?conf=1.5", files={"file": ("s.png", _png(), "image/png")}).status_code == 422


def test_detect_without_detector_returns_503(client):
    app.state.detector = None
    assert client.post("/detect", files={"file": ("s.png", _png(), "image/png")}).status_code == 503
    assert client.get("/health").json()["detector_loaded"] is False


def test_detect_metrics_exposed(client):
    client.post("/detect", files={"file": ("s.png", _png(), "image/png")})
    text = client.get("/metrics").text
    assert 'ecotri_detections_total{label="plastic"}' in text
    assert "ecotri_detection_duration_seconds_bucket" in text


# ------------------------------------------------------------------ payloads / latence / logs
def test_payload_too_large_returns_413(client, monkeypatch):
    from backend.app import main as m

    monkeypatch.setattr(m.settings, "max_upload_mb", 0.001)
    r = client.post("/predict", files={"file": ("big.png", _png((400, 400)), "image/png")})
    assert r.status_code == 413


def test_missing_file_returns_422(client):
    assert client.post("/predict").status_code == 422


def test_predict_latency_budget(classifier_dir):  # noqa: F811
    """p95 du endpoint /predict (vrai ModelService ONNX) sous 300 ms en CI."""
    from backend.app.inference import ModelService

    with TestClient(app) as c:
        app.state.service = ModelService(classifier_dir, onnx_file="model.onnx")
        app.dependency_overrides[get_service] = lambda: app.state.service
        img = _png((320, 240))
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            assert c.post("/predict", files={"file": ("a.png", img, "image/png")}).status_code == 200
            times.append((time.perf_counter() - t0) * 1000)
    app.dependency_overrides.clear()
    assert np.percentile(times, 95) < 300


def test_predictions_are_logged_as_jsonl(client):
    r = client.post(
        "/predict", files={"file": ("a.png", _png((64, 64)), "image/png")}, headers={"X-Request-ID": "req-42"}
    )
    assert r.headers["X-Request-ID"] == "req-42"
    assert pred_log.enabled
    log_file = pred_log._logger.handlers[0].baseFilename
    with open(log_file, encoding="utf-8") as f:
        lines = [json.loads(x) for x in f]
    rec = next(x for x in reversed(lines) if x.get("request_id") == "req-42")
    assert rec["event"] == "prediction" and rec["predicted_class"] == "plastic" and "brightness" in rec["features"]


# ------------------------------------------------------------------ admin
def test_admin_reload_requires_token(client):
    assert client.post("/admin/reload").status_code == 401
    assert client.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_admin_reload_from_local_dir(client, classifier_dir, detector_dir, monkeypatch):  # noqa: F811
    from backend.app import main as m

    monkeypatch.setattr(m.settings, "model_dir", classifier_dir)
    monkeypatch.setattr(m.settings, "onnx_file", "model.onnx")
    monkeypatch.setattr(m.settings, "detection_subdir", str(detector_dir))  # chemin absolu accepté par Path /
    r = client.post("/admin/reload", headers={"X-Admin-Token": "test-token"})
    assert r.status_code == 200
    assert r.json() == {
        "classifier_version": "tiny-1",
        "detector_version": "det-1",
        "model_source": "local",
        "alias": None,
    }
    h = client.get("/health").json()
    assert h["model_loaded"] and h["detector_loaded"] and h["model_version"] == "tiny-1"


# ------------------------------------------------------------------ MLflow Model Registry
def test_models_served_from_mlflow_alias(tmp_path, classifier_dir, detector_dir, monkeypatch):  # noqa: F811
    mlflow = pytest.importorskip("mlflow")
    from backend.app import model_loader

    uri = f"sqlite:///{tmp_path / 'reg.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.create_experiment("t", artifact_location=str(tmp_path / "artifacts"))
    c = mlflow.MlflowClient()
    for name, folder, src in [("cls", "serving", classifier_dir), ("det", "serving_det", detector_dir)]:
        with mlflow.start_run(experiment_id=exp) as run:
            for f in src.iterdir():
                if f.is_file():
                    mlflow.log_artifact(str(f), folder)
        c.create_registered_model(name)
        mv = c.create_model_version(name, source=f"runs:/{run.info.run_id}/{folder}", run_id=run.info.run_id)
        c.set_registered_model_alias(name, "staging", mv.version)
    s = Settings(
        model_source="mlflow",
        model_alias="staging",
        mlflow_tracking_uri=uri,
        classifier_registered_name="cls",
        detector_registered_name="det",
        model_cache_dir=tmp_path / "cache",
    )
    cdir, ddir = model_loader.classifier_dir(s), model_loader.detector_dir(s)
    assert (cdir / "model.onnx").exists() and (ddir / "metadata.json").exists()
    assert DetectionService(ddir).version == "det-1"
