"""Tests Pytest de l'API — le modèle est mocké : aucun poids nécessaire en CI."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.inference import InvalidImageError, read_image
from backend.app.main import app, get_service
from backend.app.monitoring import PredictionMonitor
from src.utils.preprocessing import cam_to_bbox, image_to_input, resize_center_crop, softmax

CLASSES = ["battery", "biological", "plastic"]


class FakeService:
    version = "test-1"
    model_file = "model_int8.onnx"
    gpu_available = False
    gradcam_available = True
    metadata = {
        "name": "EcoTri",
        "architecture": "convnext_tiny",
        "n_params": 123,
        "classes": CLASSES,
        "bins": {c: "bac" for c in CLASSES},
        "img_size": 224,
        "metrics": {"test_f1_macro": 0.95},
    }

    def predict(self, img, top_k=5):
        top = [
            {"label": "plastic", "probability": 0.9, "bin": "Bac jaune (emballages)"},
            {"label": "battery", "probability": 0.1, "bin": "Point de collecte piles"},
        ]
        return {
            "predicted_class": "plastic",
            "confidence": 0.9,
            "bin": top[0]["bin"],
            "top_k": top,
            "inference_time_ms": 12.3,
            "model_version": self.version,
        }

    def explain(self, img):
        return {
            "predicted_class": "plastic",
            "confidence": 0.9,
            "bin": "Bac jaune",
            "bbox": [0.1, 0.2, 0.6, 0.8],
            "cam": [[0.0, 0.5], [0.5, 1.0]],
            "crop_fraction": 0.875,
            "inference_time_ms": 30.0,
        }

    def visualize(self, img):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
        return buf.getvalue(), {"label": "plastic", "confidence": 0.9, "bin": "Bac jaune", "ms": 40.0}


def _png(size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 200, 30)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client():
    with TestClient(app) as c:
        app.state.service = FakeService()
        app.dependency_overrides[get_service] = lambda: app.state.service
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def client_no_model():
    with TestClient(app) as c:
        app.state.service = None
        yield c


# ------------------------------------------------------------------ endpoints
def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert "X-Process-Time-Ms" in r.headers


def test_health_degraded(client_no_model):
    r = client_no_model.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "degraded"


def test_metadata(client):
    r = client.get("/model/metadata")
    assert r.status_code == 200
    assert r.json()["classes"] == CLASSES


def test_predict_ok(client):
    r = client.post("/predict", files={"file": ("bottle.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == "plastic"
    assert 0 <= body["confidence"] <= 1
    assert body["filename"] == "bottle.png"
    assert len(body["top_k"]) == 2


def test_predict_not_an_image(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_predict_corrupted_image(client):
    r = client.post("/predict", files={"file": ("fake.png", b"\x89PNGnot-really", "image/png")})
    assert r.status_code == 400


def test_predict_without_model_returns_503(client_no_model):
    r = client_no_model.post("/predict", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 503


def test_visualize_returns_png(client):
    r = client.post("/predict/visualize", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.headers["X-Predicted-Class"] == "plastic"
    Image.open(io.BytesIO(r.content)).verify()


def test_explain_returns_cam_and_bbox(client):
    r = client.post("/predict/explain", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert len(body["bbox"]) == 4 and body["cam"][1][1] == 1.0


def test_monitoring_counts_predictions(client):
    before = client.get("/monitoring/stats").json()["total_predictions"]
    client.post("/predict", files={"file": ("a.png", _png(), "image/png")})
    stats = client.get("/monitoring/stats").json()
    assert stats["total_predictions"] == before + 1
    assert stats["class_distribution"]["plastic"] > 0


def test_docs_available(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").json()["info"]["title"].startswith("EcoTri")


# -------------------------------------------------------------- prétraitement
def test_image_to_input_shape_and_normalization():
    x = image_to_input(Image.new("RGB", (640, 480), (255, 255, 255)), 224)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[0, 0].mean(), (1 - 0.485) / 0.229, atol=1e-3)


def test_resize_center_crop_is_square():
    assert resize_center_crop(Image.new("RGB", (300, 1000)), 224).size == (224, 224)


def test_softmax_sums_to_one():
    p = softmax(np.array([1.0, 2.0, 3.0]))
    assert np.isclose(p.sum(), 1.0) and p.argmax() == 2


def test_read_image_rejects_garbage():
    with pytest.raises(InvalidImageError):
        read_image(b"definitely not an image")
    assert read_image(_png()).mode == "RGB"


def test_cam_to_bbox_localizes_hot_region():
    cam = np.zeros((7, 7), np.float32)
    cam[1:3, 4:6] = 1.0  # zone active en haut à droite
    x0, y0, x1, y1 = cam_to_bbox(cam, threshold=0.5)
    assert x0 > 0.5 and y1 < 0.5 and x1 > x0 and y1 > y0
    assert cam_to_bbox(np.zeros((7, 7), np.float32)) is None


def test_monitor_stats_and_drift():
    m = PredictionMonitor(window=10)
    for lbl, c in [("plastic", 0.9), ("plastic", 0.4), ("paper", 0.8)]:
        m.record(lbl, c, 10.0)
    s = m.stats(reference={"plastic": 0.5, "paper": 0.5})
    assert s["window_size"] == 3 and s["low_confidence_rate"] == round(1 / 3, 4)
    assert 0 < s["distribution_shift"] < 1
