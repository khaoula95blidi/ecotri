"""Évaluation du détecteur sur le TEST + export ONNX + Model Registry — étape DVC `evaluate_det`.

1. mAP50, mAP50-95, précision, rappel (global et par classe) sur le split test (Ultralytics) ;
2. export ONNX (opset 17, entrée fixe 1x3x640x640) ;
3. contrôle de parité : post-traitement NumPy du service (src/utils/yolo.py) vs Ultralytics ;
4. latence CPU ONNX Runtime (batch 1) ;
5. quality gate vs `ecotri-detector@production`, enregistrement dans le registre, bundle de
   service "serving_det/" (model.onnx + metadata.json + best.pt), alias "staging" si le gate passe.

Usage :
    python -m src.models.detection.evaluate_yolo [--auto-promote | --promote] [--no-registry]
"""

from __future__ import annotations

import argparse
import inspect
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from src.models.registry import SERVING_ARTIFACTS, metrics_for_alias, promote, quality_gate, tracking_uri
from src.utils.common import ROOT, load_json, load_params, save_json
from src.utils.yolo import decode, letterbox

DET_DIR = ROOT / "models" / "detection"
DET_REPORTS = ROOT / "reports" / "detection"


def onnx_latency(sess, imgsz: int, n: int = 30) -> float:
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    name = sess.get_inputs()[0].name
    for _ in range(3):
        sess.run(None, {name: x})
    t0 = time.perf_counter()
    for _ in range(n):
        sess.run(None, {name: x})
    return (time.perf_counter() - t0) / n * 1000


def parity_check(yolo, sess, images: list[Path], imgsz: int, conf: float, iou: float) -> float:
    """|nb détections NumPy - nb détections Ultralytics| moyen sur quelques images de test."""
    name = sess.get_inputs()[0].name
    diffs = []
    for p in images:
        img = Image.open(p).convert("RGB")
        x, r, pad = letterbox(img, imgsz)
        ours = decode(sess.run(None, {name: x})[0], r, pad, img.size, conf, iou)
        ref = yolo.predict(str(p), imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
        diffs.append(abs(len(ours) - len(ref.boxes)))
    return float(np.mean(diffs)) if diffs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--auto-promote", action="store_true")
    ap.add_argument("--no-registry", action="store_true")
    args = ap.parse_args()

    import mlflow
    import onnxruntime as ort
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})
    params = load_params(args.params)
    p, mp = params["detection"], params["mlflow"]
    data_dir = ROOT / p["processed_dir"]
    cls_info = load_json(data_dir / "classes.json")
    train_info = load_json(DET_REPORTS / "train_metrics.json")
    DET_REPORTS.mkdir(parents=True, exist_ok=True)

    # 1) métriques test
    yolo = YOLO(str(DET_DIR / "best.pt"))
    res = yolo.val(
        data=str(data_dir / "dataset.yaml"),
        split="test",
        imgsz=p["imgsz"],
        batch=p["batch"],
        project=str(ROOT / "runs" / "detect"),
        name="test",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    metrics = {
        "test_map50": float(res.box.map50),
        "test_map50_95": float(res.box.map),
        "test_precision": float(res.box.mp),
        "test_recall": float(res.box.mr),
    }
    per_class = {cls_info["classes"][int(c)]: float(m) for c, m in zip(res.box.ap_class_index, res.box.maps[res.box.ap_class_index])}

    # 2) export ONNX
    onnx_path = Path(yolo.export(format="onnx", imgsz=p["imgsz"], opset=17, dynamic=False, simplify=False))
    shutil.copy2(onnx_path, DET_DIR / "model.onnx")
    sess = ort.InferenceSession(str(DET_DIR / "model.onnx"), providers=["CPUExecutionProvider"])

    # 3) parité + 4) latence
    test_imgs = sorted((data_dir / "images" / "test").glob("*.jpg"))[:10]
    metrics["onnx_parity_mean_count_diff"] = parity_check(yolo, sess, test_imgs, p["imgsz"], p["conf"], p["iou"])
    metrics["onnx_latency_ms"] = onnx_latency(sess, p["imgsz"])
    metrics["onnx_size_mb"] = (DET_DIR / "model.onnx").stat().st_size / 1e6
    save_json({**metrics, "per_class_map50_95": per_class}, DET_REPORTS / "metrics.json")
    print({k: round(v, 4) for k, v in metrics.items()})

    # 5) gate + registre
    gate_cfg = params["quality_gate"]["detector"]
    prod = None
    if not args.no_registry:
        try:
            prod = metrics_for_alias(mp["detection_registered_model"], "production")
        except Exception as e:
            print(f"[gate] registre indisponible ({e})")
    gate = quality_gate(metrics, prod, gate_cfg, latency_key="onnx_latency_ms")
    print(f"[gate] {'OK' if gate.passed else 'REFUSÉ'} : {gate.reasons}")

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(mp["detection_experiment"])
    version = None
    with mlflow.start_run(run_id=train_info.get("mlflow_run_id")):
        mlflow.log_metrics(metrics)
        mlflow.log_metrics({f"test_map50_95_{k}": v for k, v in per_class.items()})
        mlflow.set_tag("quality_gate", "passed" if gate.passed else "failed")
        mlflow.log_artifact(str(DET_REPORTS / "metrics.json"), "evaluation")
        test_dir = ROOT / "runs" / "detect" / "test"
        for f in ["confusion_matrix_normalized.png", "BoxPR_curve.png", "val_batch0_pred.jpg"]:
            if (test_dir / f).exists():
                mlflow.log_artifact(str(test_dir / f), "evaluation")
        if not args.no_registry:
            import onnx

            kw = {"name": "onnx_model"} if "name" in inspect.signature(mlflow.onnx.log_model).parameters else {"artifact_path": "onnx_model"}
            info = mlflow.onnx.log_model(onnx.load(str(DET_DIR / "model.onnx")), registered_model_name=mp["detection_registered_model"], **kw)
            version = getattr(info, "registered_model_version", None)
        save_json(
            {
                "name": "EcoTri waste detector",
                "architecture": Path(p["model"]).stem,
                "classes": cls_info["classes"],
                "bins": cls_info["bins"],
                "imgsz": p["imgsz"],
                "conf": p["conf"],
                "iou": p["iou"],
                "version": str(version or train_info.get("mlflow_run_id", "local")[:12]),
                "mlflow_run_id": train_info.get("mlflow_run_id"),
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "metrics": {k: round(v, 4) for k, v in metrics.items()},
            },
            DET_DIR / "metadata.json",
        )
        for f in ["model.onnx", "metadata.json", "best.pt"]:
            mlflow.log_artifact(str(DET_DIR / f), SERVING_ARTIFACTS["detector"])

    if version is not None:
        name = mp["detection_registered_model"]
        mlflow.MlflowClient().set_model_version_tag(name, version, "quality_gate", "passed" if gate.passed else "failed")
        if gate.passed or args.promote:
            promote(name, version, "staging")
        if args.promote or (args.auto_promote and gate.passed):
            promote(name, version, "production")
    save_json({**gate.as_dict(), "registered_version": version, "model": "detector"}, DET_REPORTS / "gate.json")


if __name__ == "__main__":
    main()
