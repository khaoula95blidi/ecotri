"""Tests de la vraie classe ModelService (ONNX Runtime) sur un mini-modèle ONNX généré à la volée.

Pas de poids réels ni de PyTorch nécessaires : le graphe est construit avec onnx.helper
(GlobalAveragePool -> Flatten -> Gemm), ce qui suffit à valider le pipeline d'inférence.
"""

from __future__ import annotations

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from backend.app.inference import ModelService

CLASSES = ["battery", "paper", "plastic"]


@pytest.fixture
def model_dir(tmp_path):
    w = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], np.float32)  # canal dominant -> classe
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
            helper.make_node("Flatten", ["pooled"], ["flat"]),
            helper.make_node("Gemm", ["flat", "W"], ["logits"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3])],
        initializer=[helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten())],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, tmp_path / "model.onnx")
    meta = {"classes": CLASSES, "img_size": 224, "version": "tiny-1", "bins": {"plastic": "Bac jaune (emballages)"}}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    return tmp_path


def test_service_loads_and_falls_back_to_fp32(model_dir):
    s = ModelService(model_dir, onnx_file="model_int8.onnx")  # absent -> repli sur model.onnx
    assert s.model_file == "model.onnx" and s.version == "tiny-1"
    assert s.gpu_available is False
    assert s.gradcam_available is False  # pas de checkpoint .pt


def test_predict_red_image_is_battery(model_dir):
    s = ModelService(model_dir, onnx_file="model.onnx")
    out = s.predict(Image.new("RGB", (300, 200), (255, 0, 0)), top_k=3)
    assert out["predicted_class"] == "battery"
    probs = [p["probability"] for p in out["top_k"]]
    assert probs == sorted(probs, reverse=True) and np.isclose(sum(probs), 1.0, atol=1e-5)
    assert out["inference_time_ms"] >= 0


def test_predict_blue_image_maps_bin(model_dir):
    s = ModelService(model_dir, onnx_file="model.onnx")
    out = s.predict(Image.new("RGB", (224, 224), (0, 0, 255)), top_k=1)
    assert out["predicted_class"] == "plastic" and out["bin"] == "Bac jaune (emballages)"
    assert len(out["top_k"]) == 1


def test_visualize_without_checkpoint_raises(model_dir):
    s = ModelService(model_dir, onnx_file="model.onnx")
    with pytest.raises(RuntimeError):
        s.visualize(Image.new("RGB", (64, 64)))


def test_mcnemar_and_bootstrap_helpers():
    """Fonctions statistiques du benchmark (importées sans torch lourd si possible)."""
    pytest.importorskip("torch")
    from src.models.benchmark import bootstrap_f1_ci, mcnemar

    y = np.array([0, 1, 2, 0, 1, 2] * 20)
    perfect, noisy = y.copy(), y.copy()
    noisy[:30] = (noisy[:30] + 1) % 3
    assert mcnemar(y, perfect, noisy)["p_value"] < 0.001
    assert mcnemar(y, perfect, perfect)["p_value"] == 1.0
    lo, hi = bootstrap_f1_ci(y, noisy, n_boot=200)
    assert 0 < lo < hi <= 1
