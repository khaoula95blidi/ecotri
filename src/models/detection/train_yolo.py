"""Entraînement du détecteur YOLO (Ultralytics) + tracking MLflow — étape DVC `train_det`.

Transfer learning à partir des poids COCO (`detection.model`, ex. yolo11n.pt) sur le dataset
préparé par `prepare_det`. Le callback MLflow natif d'Ultralytics est désactivé : on logge
nous-mêmes paramètres, courbes par époque (results.csv), graphiques et poids, dans
l'expérience `ecotri-waste-detection` (même serveur MLflow que le classifieur).

Usage :
    python -m src.models.detection.train_yolo
    python -m src.models.detection.train_yolo --epochs 3 --fraction 0.1   # test rapide CPU
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import time
from pathlib import Path

import pandas as pd

from src.utils.common import MODELS_DIR, REPORTS_DIR, ROOT, load_params, save_json, seed_everything

DET_DIR = MODELS_DIR / "detection"
DET_REPORTS = REPORTS_DIR / "detection"


def sanitize(name: str) -> str:
    """'metrics/mAP50(B)' -> 'metrics_mAP50_B' (noms de métriques MLflow valides)."""
    return re.sub(r"[^0-9A-Za-z_\-./ ]", "_", name.strip()).replace("/", "_").strip("_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--model")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction du train (debug)")
    ap.add_argument("--device", default=None, help="0, cpu... (auto par défaut)")
    ap.add_argument("--run-name")
    args = ap.parse_args()

    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})  # tracking géré ci-dessous
    params = load_params(args.params)
    p, mp = params["detection"], params["mlflow"]
    p["epochs"] = args.epochs or p["epochs"]
    p["model"] = args.model or p["model"]
    seed_everything(p["seed"])
    data_yaml = ROOT / p["processed_dir"] / "dataset.yaml"
    work = ROOT / "runs" / "detect"

    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(mp["detection_experiment"])
    with mlflow.start_run(run_name=args.run_name or f"yolo-{Path(p['model']).stem}") as run:
        mlflow.set_tags({"stage": "training", "task": "detection", "architecture": Path(p["model"]).stem})
        mlflow.log_params({f"detection.{k}": v for k, v in p.items()})
        mlflow.log_artifact(str(ROOT / p["processed_dir"] / "stats.json"), "data")
        t0 = time.time()
        model = YOLO(p["model"])
        model.train(
            data=str(data_yaml),
            epochs=p["epochs"],
            imgsz=p["imgsz"],
            batch=p["batch"],
            patience=p["patience"],
            workers=p["workers"],
            seed=p["seed"],
            deterministic=True,
            fraction=args.fraction,
            device=args.device,
            project=str(work),
            name="train",
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        save_dir = Path(model.trainer.save_dir)
        hist = pd.read_csv(save_dir / "results.csv")
        hist.columns = [c.strip() for c in hist.columns]
        for _, row in hist.iterrows():
            step = int(row["epoch"])
            mlflow.log_metrics({sanitize(k): float(v) for k, v in row.items() if k != "epoch"}, step=step)
        best_row = hist.loc[hist["metrics/mAP50-95(B)"].idxmax()]
        summary = {
            "best_epoch": int(best_row["epoch"]),
            "val_map50": float(best_row["metrics/mAP50(B)"]),
            "val_map50_95": float(best_row["metrics/mAP50-95(B)"]),
            "train_time_min": round((time.time() - t0) / 60, 2),
            "mlflow_run_id": run.info.run_id,
        }
        mlflow.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})

        DET_DIR.mkdir(parents=True, exist_ok=True)
        DET_REPORTS.mkdir(parents=True, exist_ok=True)
        shutil.copy2(save_dir / "weights" / "best.pt", DET_DIR / "best.pt")
        hist.to_csv(DET_REPORTS / "train_history.csv", index=False)
        save_json(summary, DET_REPORTS / "train_metrics.json")
        for f in ["results.png", "labels.jpg", "confusion_matrix_normalized.png", "BoxPR_curve.png"]:
            if (save_dir / f).exists():
                mlflow.log_artifact(str(save_dir / f), "training_plots")
        mlflow.log_artifact(str(DET_DIR / "best.pt"), "checkpoint")
        print(f"[train_det] best mAP50-95 val = {summary['val_map50_95']:.4f} (époque {summary['best_epoch']})")


if __name__ == "__main__":
    main()
