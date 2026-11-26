"""Tests unitaires des composants MODÈLE : quality gate, registre MLflow, validation croisée, losses, architecture."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.cross_validate import cross_validate_features
from src.models.registry import quality_gate

GATE = {"metric": "test_f1_macro", "min_value": 0.85, "max_regression": 0.005, "max_latency_ms": 150}


def test_gate_passes_when_better_than_production():
    r = quality_gate({"test_f1_macro": 0.93, "lat": 40}, {"test_f1_macro": 0.92}, GATE, "lat")
    assert r.passed and r.candidate == 0.93 and r.production == 0.92


def test_gate_tolerates_small_regression_only():
    assert quality_gate({"test_f1_macro": 0.917}, {"test_f1_macro": 0.92}, GATE).passed
    r = quality_gate({"test_f1_macro": 0.90}, {"test_f1_macro": 0.92}, GATE)
    assert not r.passed and "régression" in r.reasons[0]


def test_gate_rejects_below_threshold_or_too_slow_or_missing_metric():
    assert not quality_gate({"test_f1_macro": 0.80}, None, GATE).passed
    assert not quality_gate({"test_f1_macro": 0.95, "lat": 300}, None, GATE, "lat").passed
    assert not quality_gate({"accuracy": 0.99}, None, GATE).passed


def test_gate_without_production_uses_absolute_threshold():
    assert quality_gate({"test_f1_macro": 0.86}, None, GATE).passed


def test_registry_promote_and_rollback(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from src.models import registry

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'r.db'}")
    mlflow.set_tracking_uri(registry.tracking_uri())
    c = mlflow.MlflowClient()
    c.create_registered_model("m")
    versions = []
    for f1 in (0.90, 0.93):
        with mlflow.start_run() as run:
            mlflow.log_metric("test_f1_macro", f1)
        mv = c.create_model_version("m", source=f"runs:/{run.info.run_id}/x", run_id=run.info.run_id)
        versions.append(str(mv.version))
    registry.promote("m", versions[0], "production")
    registry.promote("m", versions[1], "production")
    assert str(registry.version_for_alias("m", "production").version) == versions[1]
    assert registry.metrics_for_alias("m", "production")["test_f1_macro"] == pytest.approx(0.93)
    assert registry.rollback("m") == versions[0]
    assert str(registry.version_for_alias("m", "production").version) == versions[0]
    assert registry.version_for_alias("m", "staging") is None


def test_cross_validation_on_separable_features():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 40)
    X = rng.normal(0, 0.3, (120, 8)) + np.eye(3)[y] @ rng.normal(0, 3, (3, 8))
    res = cross_validate_features(X, y, n_splits=5)
    assert len(res["folds"]) == 5
    assert res["cv_f1_macro_mean"] > 0.9 and res["cv_f1_macro_std"] < 0.1


def test_focal_loss_and_class_weights():
    torch = pytest.importorskip("torch")
    from src.models.losses import FocalLoss, build_criterion, compute_class_weights

    w = compute_class_weights([100, 10])
    assert w[1] > w[0] and torch.isclose(w.mean(), torch.tensor(1.0))
    logits = torch.tensor([[4.0, -4.0], [0.1, 0.0]])
    target = torch.tensor([0, 0])
    focal, ce = FocalLoss(gamma=2.0)(logits, target), torch.nn.functional.cross_entropy(logits, target)
    assert focal < ce  # les exemples faciles sont sous-pondérés
    soft = torch.tensor([[0.7, 0.3], [0.5, 0.5]])  # cibles MixUp/CutMix
    assert torch.isfinite(FocalLoss()(logits, soft))
    with pytest.raises(ValueError):
        build_criterion("nope", None, 2.0, 0.0)


def test_architecture_forward_and_freeze():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from src.models.architecture import build_model, count_params, set_backbone_trainable

    model = build_model("mobilenetv3_small_050", num_classes=12, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 96, 96)).shape == (2, 12)
    set_backbone_trainable(model, False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < trainable < count_params(model)
