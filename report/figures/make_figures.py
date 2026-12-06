"""Génère les figures du rapport LaTeX à partir des métriques versionnées du dépôt.

Usage (depuis la racine du repo) :
    python report/figures/make_figures.py

Entrées : data/processed/stats.json, data/processed_detection/stats.json,
          reports/classification_report.csv, reports/detection/*.{csv,json}
Sorties : report/figures/*.png
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# Palette de référence (mode clair, impression)
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#b3b3b3"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlesize": 10,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": TEXT_2,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def recessive(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def class_distribution() -> None:
    stats = load("data/processed/stats.json")
    counts = pd.Series(stats["class_counts_train"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.barh(counts.index, counts.values, color=BLUE, height=0.68)
    for y, v in enumerate(counts.values):
        ax.text(v + 40, y, f"{v:,}".replace(",", " "), va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("Images d'entraînement")
    n_train = f"{stats['splits']['train']:,}".replace(",", " ")
    ax.set_title(f"Répartition des classes (train, n = {n_train})")
    ax.set_xlim(0, counts.max() * 1.12)
    recessive(ax)
    fig.savefig(OUT / "class_distribution.png")
    plt.close(fig)


def per_class_f1() -> None:
    df = pd.read_csv(ROOT / "reports/classification_report.csv", index_col=0)
    macro = df.loc["macro avg", "f1-score"]
    df = df.drop(index=["accuracy", "macro avg", "weighted avg"]).sort_values("f1-score")
    labels = [f"{c}  (n={int(s)})" for c, s in zip(df.index, df["support"])]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    y = range(len(df))
    ax.hlines(y, 0.85, df["f1-score"], color=GRID, linewidth=2)
    ax.scatter(df["f1-score"], y, s=46, color=BLUE, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(macro, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(macro, len(df) - 0.4, f" F1-macro = {macro:.3f}", color=TEXT_2, fontsize=8, va="bottom")
    for yi, v in zip(y, df["f1-score"]):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0.85, 1.005)
    ax.set_ylim(-0.6, len(df) + 0.2)
    ax.set_xlabel("F1 (jeu de test, axe tronqué à 0,85)")
    ax.set_title("F1 par classe : MobileNetV3-Large, ONNX servi")
    recessive(ax)
    fig.savefig(OUT / "per_class_f1.png")
    plt.close(fig)


def yolo_curve() -> None:
    d = pd.read_csv(ROOT / "reports/detection/train_history.csv")
    d.columns = [c.strip() for c in d.columns]
    best = load("reports/detection/train_metrics.json")["best_epoch"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(d["epoch"], d["metrics/mAP50(B)"], color=BLUE, linewidth=2, label="mAP50 (val)")
    ax.plot(d["epoch"], d["metrics/mAP50-95(B)"], color=ORANGE, linewidth=2, label="mAP50-95 (val)")
    ax.axvline(best, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(best + 0.8, 0.305, f"meilleure époque ({best})", color=TEXT_2, fontsize=8)
    last = d.iloc[-1]
    ax.text(last["epoch"] + 1, last["metrics/mAP50(B)"], "mAP50", color=TEXT, fontsize=8, va="center")
    ax.text(last["epoch"] + 1, last["metrics/mAP50-95(B)"], "mAP50-95", color=TEXT, fontsize=8, va="center")
    ax.set_xlim(0, last["epoch"] + 12)
    ax.set_ylim(0, 0.32)
    ax.set_xlabel("Époque")
    ax.set_ylabel("mAP (validation)")
    ax.set_title("YOLO11s, 960 px : apprentissage sur TACO (arrêt anticipé, patience 30)")
    ax.legend(frameon=False, loc="upper left", fontsize=8, labelcolor=TEXT)
    recessive(ax, axis="y")
    fig.savefig(OUT / "yolo_training.png")
    plt.close(fig)


def detection_per_class() -> None:
    m = load("reports/detection/metrics.json")["per_class_map50_95"]
    boxes = load("data/processed_detection/stats.json")["boxes_per_split"]["test"]
    classes = ["plastic", "metal", "paper_cardboard", "other", "glass", "organic", "battery"]
    vals = [m.get(c) for c in classes]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    y = range(len(classes))[::-1]
    for yi, c, v in zip(y, classes, vals):
        n = boxes.get(c, 0)
        if v is None:
            ax.text(0.004, yi, "non évaluable : aucune boîte en test", va="center", fontsize=7.5, color=TEXT_2)
            continue
        ax.barh(yi, v, color=BLUE if n >= 20 else GRAY, height=0.62)
        ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=7.5, color=TEXT_2)
    def n_boxes(c: str) -> str:
        n = boxes.get(c, 0)
        return f"{n} boîte" if n <= 1 else f"{n} boîtes"

    ax.set_yticks(list(y), [f"{c}  ({n_boxes(c)})" for c in classes])
    ax.set_xlim(0, 0.4)
    ax.set_ylim(-0.7, len(classes) - 0.4)
    ax.set_xlabel("mAP50-95 (jeu de test)")
    ax.set_title("YOLO11s : mAP50-95 par classe (test)")
    recessive(ax)
    fig.savefig(OUT / "detection_per_class.png")
    plt.close(fig)


def copy_pipeline_figures() -> None:
    """Copie les figures produites par `dvc repro` (étape evaluate) : dossier report/ autonome."""
    for name in ("confusion_matrix.png", "gradcam_examples.png"):
        shutil.copy2(ROOT / "reports" / name, OUT / name)


if __name__ == "__main__":
    copy_pipeline_figures()
    class_distribution()
    per_class_f1()
    yolo_curve()
    detection_per_class()
    print("figures écrites dans", OUT)
