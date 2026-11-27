"""Évaluation sur le test set + export ONNX + quantification INT8 + registre MLflow.

Usage :
    python -m src.models.evaluate                 # évalue, exporte, enregistre ; alias "staging" si le gate passe
    python -m src.models.evaluate --auto-promote  # + alias "production" si le gate passe (Continuous Training)
    python -m src.models.evaluate --promote       # + alias "production" forcé

Sorties :
    models/model.onnx, models/model_int8.onnx, models/metadata.json
    reports/metrics.json, reports/confusion_matrix.png, reports/classification_report.csv,
    reports/gradcam_examples.png, reports/gate.json
    MLflow : métriques + artefacts d'évaluation + bundle de service "serving/" + version du Model Registry
"""

from __future__ import annotations

import argparse
import inspect
import os
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import (  # noqa: E402
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)

from src.data.dataset import build_dataloaders  # noqa: E402
from src.models.architecture import build_model, count_params  # noqa: E402
from src.models.registry import (  # noqa: E402
    SERVING_ARTIFACTS,
    metrics_for_alias,
    promote,
    quality_gate,
    tracking_uri,
)
from src.utils.common import (  # noqa: E402
    BIN_MAPPING,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODELS_DIR,
    REPORTS_DIR,
    ROOT,
    load_params,
    save_json,
)
from src.utils.gradcam import gradcam_image  # noqa: E402
from src.utils.image_stats import FEATURES, compute_image_stats  # noqa: E402
from src.utils.preprocessing import image_to_input  # noqa: E402


def load_checkpoint(path=MODELS_DIR / "best.pt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


@torch.no_grad()
def predict_torch(model, loader, max_batches=0):
    probs, targets = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        probs.append(model(x).softmax(1).numpy())
        targets.append(y.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def export_onnx(model, img_size: int, path) -> None:
    dummy = torch.randn(1, 3, img_size, img_size)
    kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # exporteur TorchScript : stable pour les CNN
    torch.onnx.export(model, dummy, str(path), **kwargs)
    onnx.checker.check_model(onnx.load(str(path)))


class ArrayCalibrationReader(CalibrationDataReader):
    """Fournit des batches de calibration (images du jeu de VALIDATION, jamais du test)."""

    def __init__(self, batches: list[np.ndarray], input_name: str = "input"):
        self._it = iter([{input_name: b} for b in batches])

    def get_next(self):
        return next(self._it, None)


def calibration_batches(loader, n_images: int = 128) -> list[np.ndarray]:
    out, n = [], 0
    for x, _ in loader:
        for img in x.numpy():
            out.append(img[None].astype(np.float32))
            n += 1
            if n >= n_images:
                return out
    return out


QUANT_CANDIDATES = [
    # Seule variante retenue : quantification DYNAMIQUE des MatMul/Gemm (poids INT8).
    # Mesuré sur ConvNeXt-T / garbage-classification (test) : F1-macro 0,929 -> 0,927, latence -25 %.
    # Les variantes statiques QDQ ont été écartées après mesure : F1 0,33 à 0,90 (LayerNorm/GELU).
    ("dynamic_matmul", {"dynamic": True}),
]


def quantize_static_variant(fp32, int8, calib: list[np.ndarray], op_types=None, percentile=False) -> None:
    from onnxruntime.quantization import CalibrationMethod

    pre = str(int8).replace(".onnx", "_pre.onnx")
    quant_pre_process(str(fp32), pre)
    kw = {"op_types_to_quantize": op_types} if op_types else {}
    if percentile:
        kw["calibrate_method"] = CalibrationMethod.Percentile
        kw["extra_options"] = {"CalibPercentile": 99.99}
    quantize_static(
        pre,
        str(int8),
        ArrayCalibrationReader(calib),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        **kw,
    )
    os.remove(pre)


def quantize_int8(fp32, int8, calib, val_df, img_size: int, max_drop: float = 0.01, n_val: int = 0) -> dict:
    """Essaie plusieurs variantes INT8, les évalue sur la VALIDATION et garde la première dont la
    chute de F1-macro vs FP32 reste <= max_drop (0,01). Si aucune ne convient, le service utilise FP32.

    Retourne {"method", "serving_file", "val_f1_fp32", "val_f1_int8", "tried"}.
    """
    # Validation COMPLÈTE par défaut : sur un sous-échantillon, le F1-macro à 12 classes est trop
    # bruité (constaté : -0,005 sur 400 images de validation mais -0,033 sur le test).
    val = val_df.sample(min(n_val, len(val_df)), random_state=0) if n_val else val_df
    _, f1_ref = ort_eval(ort_session(fp32), val, img_size)
    tried = {}
    for name, cfg in QUANT_CANDIDATES:
        try:
            if cfg.get("dynamic"):
                quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
            else:
                quantize_static_variant(
                    fp32, int8, calib, cfg.get("op_types_to_quantize"), cfg.get("percentile", False)
                )
        except Exception as e:  # opérateur non supporté, etc.
            print(f"[quant] {name} impossible ({e})")
            continue
        _, f1 = ort_eval(ort_session(int8), val, img_size)
        tried[name] = round(f1, 4)
        print(f"[quant] {name}: F1 val {f1:.4f} (FP32 {f1_ref:.4f})")
        if f1_ref - f1 <= max_drop:
            return {"method": name, "serving_file": "model_int8.onnx", "val_f1_fp32": f1_ref, "val_f1_int8": f1, "tried": tried}
    # aucune variante acceptable : le fichier INT8 restant n'est pas servi, on SERT le FP32
    print("[quant] aucune variante INT8 ne respecte la tolérance -> service en FP32")
    return {"method": "fp32_fallback", "serving_file": "model.onnx", "val_f1_fp32": f1_ref, "val_f1_int8": None, "tried": tried}


def ort_session(path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def ort_eval(sess, df: pd.DataFrame, img_size: int, limit: int = 0) -> tuple[float, float]:
    """Évalue le pipeline de SERVICE réel (prétraitement NumPy + ONNX Runtime)."""
    df = df.head(limit) if limit else df
    preds = []
    for p in df["path"]:
        x = image_to_input(Image.open(ROOT / p), img_size)
        preds.append(int(sess.run(None, {"input": x})[0].argmax()))
    y = df["target"].to_numpy()
    return float(accuracy_score(y, preds)), float(f1_score(y, preds, average="macro"))


def benchmark_latency(sess, img_size: int, n: int = 50) -> float:
    x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"input": x})
    t0 = time.perf_counter()
    for _ in range(n):
        sess.run(None, {"input": x})
    return (time.perf_counter() - t0) / n * 1000


def plot_confusion(cm: np.ndarray, classes: list[str], path) -> None:
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=7)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title("Matrice de confusion normalisée (test)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gradcam_examples(model, df: pd.DataFrame, classes, img_size: int, path, n: int = 8) -> None:
    sample = df.groupby("target").head(1).head(n)
    fig, axes = plt.subplots(2, (len(sample) + 1) // 2, figsize=(4 * ((len(sample) + 1) // 2), 8))
    for ax, (_, row) in zip(np.ravel(axes), sample.iterrows()):
        overlay, pred, probs, _, _ = gradcam_image(
            model, Image.open(ROOT / row["path"]), img_size, 300, label_fn=lambda i: classes[i]
        )
        ax.imshow(overlay)
        ax.set_title(f"réel: {row['label']}\nprédit: {classes[pred]} ({probs[pred]:.2f})", fontsize=9)
        ax.axis("off")
    for ax in np.ravel(axes)[len(sample):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train_distribution(processed) -> dict[str, float]:
    """Distribution des classes du train : référence pour détecter une dérive en production."""
    counts = pd.read_csv(processed / "train.csv")["label"].value_counts(normalize=True)
    return {k: round(float(v), 4) for k, v in counts.items()}


def reference_stats(processed, model, loaders, n_max: int = 1000, seed: int = 42) -> dict:
    """Distributions de référence pour la détection de dérive en production :
    descripteurs d'image sur un échantillon du TRAIN + confiances du modèle sur la VALIDATION."""
    df = pd.read_csv(processed / "train.csv")
    df = df.sample(min(n_max, len(df)), random_state=seed)
    feats = {f: [] for f in FEATURES}
    for p in df["path"]:
        for k, v in compute_image_stats(Image.open(ROOT / p)).items():
            feats[k].append(round(v, 5))
    probs, _ = predict_torch(model, loaders["val"])
    return {
        "n_samples": len(df),
        "features": feats,
        "confidence": [round(float(c), 5) for c in probs.max(1)],
        "class_distribution": train_distribution(processed),
    }


def log_onnx_to_registry(path, registered_name: str):
    kw = {"name": "onnx_model"} if "name" in inspect.signature(mlflow.onnx.log_model).parameters \
        else {"artifact_path": "onnx_model"}
    info = mlflow.onnx.log_model(onnx.load(str(path)), registered_model_name=registered_name, **kw)
    return getattr(info, "registered_model_version", None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    ap.add_argument("--promote", action="store_true", help="alias 'production' dans le registre (forcé)")
    ap.add_argument("--auto-promote", action="store_true", help="alias 'production' si le quality gate passe (CT)")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--ort-limit", type=int, default=0, help="nb max d'images pour l'éval ONNX")
    ap.add_argument("--no-registry", action="store_true")
    args = ap.parse_args()

    params = load_params(args.params)
    dp, mp = params["data"], params["mlflow"]
    processed = ROOT / dp["processed_dir"]
    model, ckpt = load_checkpoint()
    classes, img_size = ckpt["classes"], ckpt["img_size"]
    REPORTS_DIR.mkdir(exist_ok=True)

    # 1) Métriques PyTorch sur le test
    loaders, _ = build_dataloaders(processed, img_size, 64, params["train"]["num_workers"])
    probs, y = predict_torch(model, loaders["test"], args.max_batches)
    pred = probs.argmax(1)
    labels = list(range(len(classes)))
    metrics = {
        "test_accuracy": float(accuracy_score(y, pred)),
        "test_f1_macro": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "test_f1_weighted": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "test_top2_accuracy": float(top_k_accuracy_score(y, probs, k=2, labels=labels)),
    }
    report = classification_report(y, pred, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(REPORTS_DIR / "classification_report.csv")
    plot_confusion(confusion_matrix(y, pred, labels=labels), classes, REPORTS_DIR / "confusion_matrix.png")
    test_df = pd.read_csv(processed / "test.csv")
    plot_gradcam_examples(model, test_df, classes, img_size, REPORTS_DIR / "gradcam_examples.png")

    # 2) Export ONNX + quantification INT8 statique, validée sur le jeu de validation
    fp32, int8 = MODELS_DIR / "model.onnx", MODELS_DIR / "model_int8.onnx"
    export_onnx(model, img_size, fp32)
    val_df = pd.read_csv(processed / "val.csv")
    quant = quantize_int8(fp32, int8, calibration_batches(loaders["val"]), val_df, img_size)
    quant_method = quant["method"]

    x = torch.randn(2, 3, img_size, img_size)
    with torch.no_grad():
        ref = model(x).numpy()
    s32, s8 = ort_session(fp32), ort_session(int8)
    metrics["onnx_max_abs_diff"] = float(np.abs(s32.run(None, {"input": x.numpy()})[0] - ref).max())
    metrics["onnx_fp32_latency_ms"] = benchmark_latency(s32, img_size)
    metrics["onnx_int8_latency_ms"] = benchmark_latency(s8, img_size)
    metrics["onnx_fp32_size_mb"] = fp32.stat().st_size / 1e6
    metrics["onnx_int8_size_mb"] = int8.stat().st_size / 1e6
    acc32, f132 = ort_eval(s32, test_df, img_size, args.ort_limit)
    acc8, f18 = ort_eval(s8, test_df, img_size, args.ort_limit)
    metrics.update({"onnx_fp32_test_accuracy": acc32, "onnx_fp32_test_f1_macro": f132,
                    "onnx_int8_test_accuracy": acc8, "onnx_int8_test_f1_macro": f18})
    serving_int8 = quant["serving_file"] == "model_int8.onnx"
    metrics["serving_latency_ms"] = metrics["onnx_int8_latency_ms" if serving_int8 else "onnx_fp32_latency_ms"]
    metrics["serving_test_f1_macro"] = f18 if serving_int8 else f132
    save_json(metrics, REPORTS_DIR / "metrics.json")
    save_json(quant, REPORTS_DIR / "quantization.json")
    mlflow_params = {"quantization": quant_method, "serving_file": quant["serving_file"]}
    print({k: round(v, 4) for k, v in metrics.items()})

    # 3) Référence pour la détection de dérive (lue par l'API au démarrage)
    save_json(reference_stats(processed, model, loaders), MODELS_DIR / "reference_stats.json")

    # 4) Quality gate vs modèle "production" du registre
    gate_cfg = params["quality_gate"]["classifier"]
    prod_metrics = None if args.no_registry else safe_production_metrics(mp["registered_model"])
    gate = quality_gate(metrics, prod_metrics, gate_cfg, latency_key="serving_latency_ms")
    print(f"[gate] {'OK' if gate.passed else 'REFUSÉ'} : {gate.reasons}")

    # 5) MLflow : on reprend le run d'entraînement, on enregistre le modèle et son bundle de service
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(mp["experiment"])
    version = None
    with mlflow.start_run(run_id=ckpt.get("mlflow_run_id")):
        mlflow.log_metrics(metrics)
        # tags (et non params) : une ré-évaluation du même run peut changer ces valeurs
        mlflow.set_tags({f"eval.{k}": v for k, v in mlflow_params.items()})
        mlflow.set_tag("quality_gate", "passed" if gate.passed else "failed")
        for f in ["metrics.json", "quantization.json", "confusion_matrix.png", "classification_report.csv", "gradcam_examples.png"]:
            mlflow.log_artifact(str(REPORTS_DIR / f), "evaluation")
        if not args.no_registry:
            version = log_onnx_to_registry(fp32, mp["registered_model"])
        write_metadata(ckpt, model, classes, img_size, metrics, processed, quant_method, version, quant["serving_file"])
        # bundle de service : tout ce dont l'API a besoin pour servir CETTE version
        for f in ["model_int8.onnx", "model.onnx", "metadata.json", "reference_stats.json", "best.pt"]:
            mlflow.log_artifact(str(MODELS_DIR / f), SERVING_ARTIFACTS["classifier"])

    if version is not None:
        name = mp["registered_model"]
        client = mlflow.MlflowClient()
        client.set_model_version_tag(name, version, "quality_gate", "passed" if gate.passed else "failed")
        if gate.passed or args.promote:
            promote(name, version, "staging")
        if args.promote or (args.auto_promote and gate.passed):
            promote(name, version, "production")
    save_json({**gate.as_dict(), "registered_version": version, "model": "classifier"}, REPORTS_DIR / "gate.json")


def safe_production_metrics(name: str) -> dict | None:
    try:
        return metrics_for_alias(name, "production")
    except Exception as e:  # registre injoignable : le gate n'utilise que les seuils absolus
        print(f"[gate] registre indisponible ({e}) : comparaison à la production ignorée")
        return None


def write_metadata(ckpt, model, classes, img_size, metrics, processed, quant_method, version, serving_file) -> None:
    """Métadonnées lues par l'API (/model/metadata)."""
    save_json(
        {
            "name": "EcoTri waste classifier",
            "architecture": ckpt["model_name"],
            "n_params": count_params(model),
            "classes": classes,
            "bins": {c: BIN_MAPPING.get(c, "Inconnu") for c in classes},
            "img_size": img_size,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "version": str(version or str(ckpt.get("mlflow_run_id", "local"))[:12]),
            "mlflow_run_id": ckpt.get("mlflow_run_id"),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "metrics": {k: round(v, 4) for k, v in metrics.items()},
            "train_distribution": train_distribution(processed),
            "quantization": quant_method,
            "serving_file": serving_file,
        },
        MODELS_DIR / "metadata.json",
    )


if __name__ == "__main__":
    main()
