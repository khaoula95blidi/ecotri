"""Benchmark rigoureux multi-architectures (même données, même budget d'entraînement, même seed).

Pour chaque modèle entraîné dans models/benchmark/<arch>/best.pt :
  - métriques de test : accuracy, F1-macro (+ IC 95 % par bootstrap), F1-weighted, top-2
  - coût : nb de paramètres, temps d'entraînement, taille ONNX FP32 / FP16 / INT8
  - vitesse : latence CPU batch=1 (ONNX Runtime) FP32 / INT8, F1 après quantification INT8
  - significativité : test de McNemar de chaque modèle contre le meilleur
Sorties : reports/benchmark/{benchmark.csv, f1_ci.png, pareto.png}, models/benchmark_summary.json
(servi par l'API sur /model/benchmark), run MLflow parent "benchmark".

Usage :
    python -m src.models.benchmark              # modèles listés dans params.yaml > benchmark.models
    python -m src.models.benchmark --models mobilenetv3_large_100 convnext_tiny
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score  # noqa: E402

from src.data.dataset import build_dataloaders  # noqa: E402
from src.models.architecture import build_model, count_params  # noqa: E402
from src.models.evaluate import calibration_batches, export_onnx, quantize_static_variant  # noqa: E402
from src.utils.common import MODELS_DIR, REPORTS_DIR, ROOT, load_json, load_params, save_json  # noqa: E402

BENCH_DIR = MODELS_DIR / "benchmark"


# --------------------------------------------------------------------------- #
# Statistiques
# --------------------------------------------------------------------------- #
def bootstrap_f1_ci(y: np.ndarray, pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """IC 95 % du F1-macro par rééchantillonnage bootstrap du test set."""
    rng = np.random.default_rng(seed)
    labels = np.unique(y)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        scores.append(f1_score(y[idx], pred[idx], average="macro", labels=labels, zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Test de McNemar : les deux modèles se trompent-ils sur les MÊMES images ?

    b = A juste / B faux, c = A faux / B juste. Test binomial exact si b+c < 25,
    sinon chi² avec correction de continuité (1 ddl).
    """
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    if n < 25:
        k = min(b, c)
        p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    else:
        stat = (abs(b - c) - 1) ** 2 / n
        p = math.erfc(math.sqrt(stat / 2))  # survie du chi² à 1 ddl
    return {"b": b, "c": c, "p_value": float(min(1.0, p))}


# --------------------------------------------------------------------------- #
# Inférence
# --------------------------------------------------------------------------- #
def load_ckpt(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


@torch.no_grad()
def collect_test(loader, max_batches: int = 0) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        xs.append(x.numpy())
        ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


@torch.no_grad()
def torch_probs(model, x: np.ndarray, bs: int = 64) -> np.ndarray:
    out = [model(torch.from_numpy(x[i : i + bs])).softmax(1).numpy() for i in range(0, len(x), bs)]
    return np.concatenate(out)


def ort_preds(sess: ort.InferenceSession, x: np.ndarray, bs: int = 64) -> np.ndarray:
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: x[i : i + bs]})[0].argmax(1) for i in range(0, len(x), bs)])


def latency_ms(sess: ort.InferenceSession, img_size: int, n: int = 30) -> float:
    name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
    for _ in range(3):
        sess.run(None, {name: x})
    t0 = time.perf_counter()
    for _ in range(n):
        sess.run(None, {name: x})
    return (time.perf_counter() - t0) / n * 1000


def to_fp16(src: Path, dst: Path) -> bool:
    try:
        from onnxconverter_common import float16
    except ImportError:
        return False
    model = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    onnx.save(model, str(dst))
    return True


# --------------------------------------------------------------------------- #
# Graphiques
# --------------------------------------------------------------------------- #
def plot_f1_ci(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    err = np.array([df["f1_macro"] - df["f1_ci_low"], df["f1_ci_high"] - df["f1_macro"]])
    colors = ["#22a35a" if b else "#94a3b8" for b in df["is_best"]]
    ax.barh(df["model"], df["f1_macro"], xerr=err, color=colors, capsize=4)
    ax.set_xlabel("F1-macro (test) — IC 95 % bootstrap")
    ax.set_xlim(max(0, df["f1_ci_low"].min() - 0.05), 1)
    ax.invert_yaxis()
    ax.set_title("Benchmark des architectures")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pareto(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = 40 + 400 * df["n_params_m"] / df["n_params_m"].max()
    ax.scatter(df["latency_int8_ms"], df["f1_macro"], s=sizes, alpha=0.6, color="#22a35a")
    for _, r in df.iterrows():
        ax.annotate(f"{r['model']}\n{r['n_params_m']:.1f}M", (r["latency_int8_ms"], r["f1_macro"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Latence CPU ONNX INT8 (ms, batch=1)")
    ax.set_ylabel("F1-macro (test)")
    ax.set_title("Compromis précision / latence (taille = nb de paramètres)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    params = load_params(args.params)
    bp, dp, mp = params["benchmark"], params["data"], params["mlflow"]
    archs = args.models or bp["models"]
    out = REPORTS_DIR / "benchmark"
    out.mkdir(parents=True, exist_ok=True)

    loaders, classes = build_dataloaders(ROOT / dp["processed_dir"], dp["img_size"], 64, 0)
    x_test, y = collect_test(loaders["test"], args.max_batches)
    labels = list(range(len(classes)))
    calib = calibration_batches(loaders["val"])  # validation uniquement (pas de fuite vers le test)

    rows, preds = [], {}
    for arch in archs:
        ckpt_path = BENCH_DIR / arch / "best.pt"
        if not ckpt_path.exists():
            print(f"[skip] {arch} : {ckpt_path} absent (lancer `dvc repro train_bench`)")
            continue
        model, ckpt = load_ckpt(ckpt_path)
        probs = torch_probs(model, x_test)
        pred = probs.argmax(1)
        preds[arch] = pred
        lo, hi = bootstrap_f1_ci(y, pred, args.n_boot)

        d = BENCH_DIR / arch
        fp32, fp16, int8 = d / "model.onnx", d / "model_fp16.onnx", d / "model_int8.onnx"
        export_onnx(model, dp["img_size"], fp32)
        has_fp16 = to_fp16(fp32, fp16)
        # même variante pour toutes les architectures (comparaison équitable) : Conv/MatMul/Gemm per-channel
        quantize_static_variant(fp32, int8, calib, ["Conv", "MatMul", "Gemm"])
        quant_method = "static_qdq_conv_matmul"
        s32 = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
        s8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
        pred8 = ort_preds(s8, x_test)

        hist_path = d / "train_history.csv"
        train_time = float(pd.read_csv(hist_path)["epoch_time_s"].sum()) if hist_path.exists() else float("nan")
        tm = load_json(d / "train_metrics.json") if (d / "train_metrics.json").exists() else {}
        rows.append(
            {
                "model": arch,
                "n_params_m": count_params(model) / 1e6,
                "accuracy": accuracy_score(y, pred),
                "f1_macro": f1_score(y, pred, average="macro", labels=labels, zero_division=0),
                "f1_ci_low": lo,
                "f1_ci_high": hi,
                "f1_weighted": f1_score(y, pred, average="weighted", labels=labels, zero_division=0),
                "top2_accuracy": top_k_accuracy_score(y, probs, k=2, labels=labels),
                "f1_macro_int8": f1_score(y, pred8, average="macro", labels=labels, zero_division=0),
                "size_fp32_mb": fp32.stat().st_size / 1e6,
                "size_fp16_mb": fp16.stat().st_size / 1e6 if has_fp16 else float("nan"),
                "size_int8_mb": int8.stat().st_size / 1e6,
                "latency_fp32_ms": latency_ms(s32, dp["img_size"]),
                "latency_int8_ms": latency_ms(s8, dp["img_size"]),
                "quantization": quant_method,
                "train_time_min": train_time / 60,
                "best_epoch": ckpt.get("epoch"),
                "mlflow_run_id": tm.get("mlflow_run_id") or ckpt.get("mlflow_run_id"),
            }
        )
        print(f"[bench] {arch}: F1={rows[-1]['f1_macro']:.4f} [{lo:.3f}, {hi:.3f}] "
              f"INT8={rows[-1]['latency_int8_ms']:.1f} ms")

    if not rows:
        raise SystemExit("Aucun modèle à comparer.")
    df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    best = df.loc[0, "model"]
    df["is_best"] = df["model"] == best
    tests = {m: mcnemar(y, preds[best], preds[m]) for m in df["model"] if m != best}
    df["mcnemar_p_vs_best"] = df["model"].map(lambda m: tests[m]["p_value"] if m in tests else np.nan)
    df["significantly_worse"] = df["mcnemar_p_vs_best"] < 0.05

    # Recommandation : meilleur F1 sous contrainte de latence (budget de production)
    budget = bp.get("latency_budget_ms", 100)
    eligible = df[df["latency_int8_ms"] <= budget]
    recommended = (eligible if len(eligible) else df).iloc[0]["model"]

    df.to_csv(out / "benchmark.csv", index=False)
    plot_f1_ci(df, out / "f1_ci.png")
    plot_pareto(df, out / "pareto.png")
    summary = {
        "best_model": best,
        "recommended_model": recommended,
        "latency_budget_ms": budget,
        "n_test": int(len(y)),
        "epochs_budget": bp.get("epochs"),
        "results": [
            {k: (None if isinstance(v, float) and math.isnan(v) else (round(v, 4) if isinstance(v, float) else v))
             for k, v in r.items()}
            for r in df.drop(columns=["is_best"]).to_dict(orient="records")
        ],
    }
    for r in summary["results"]:
        r["significantly_worse"] = bool(r["significantly_worse"])
    save_json(summary, out / "benchmark.json")
    save_json(summary, MODELS_DIR / "benchmark_summary.json")

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(mp["experiment"])
    with mlflow.start_run(run_name="benchmark"):
        mlflow.set_tags({"stage": "benchmark", "best_model": best, "recommended_model": recommended})
        mlflow.log_params({"models": ",".join(df["model"]), "latency_budget_ms": budget, "n_boot": args.n_boot})
        for _, r in df.iterrows():
            for k in ["f1_macro", "accuracy", "latency_int8_ms", "size_int8_mb", "f1_macro_int8"]:
                mlflow.log_metric(f"{r['model']}.{k}", float(r[k]))
        mlflow.log_artifacts(str(out), "benchmark")
    print(df[["model", "f1_macro", "f1_ci_low", "f1_ci_high", "latency_int8_ms", "mcnemar_p_vs_best"]].to_string())
    print(f"Meilleur : {best} | Recommandé (latence <= {budget} ms) : {recommended}")


if __name__ == "__main__":
    main()
