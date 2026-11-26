"""Baseline + validation croisée stratifiée (étape DVC `cross_validate`).

Le fine-tuning complet d'un CNN en k-fold coûterait k entraînements GPU. On mesure donc la
variance de la performance avec une baseline peu coûteuse et standard :
    embeddings figés d'un CNN pré-entraîné ImageNet (timm, num_classes=0)
    + régression logistique multinomiale, StratifiedKFold(k) sur train + val.
Le test set n'est jamais utilisé ici. Résultat : F1-macro moyen ± écart-type, loggé dans MLflow
(run "cv-baseline") — c'est le point de référence que les CNN fine-tunés doivent battre.

Usage : python -m src.models.cross_validate
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.common import REPORTS_DIR, ROOT, load_params, save_json


def cross_validate_features(X: np.ndarray, y: np.ndarray, n_splits: int = 5, C: float = 1.0, seed: int = 42) -> dict:
    """k-fold stratifié d'une régression logistique sur des features ; retourne moyennes, écarts-types et folds."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for k, (tr, va) in enumerate(skf.split(X, y)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[va])
        folds.append(
            {
                "fold": k,
                "accuracy": float(accuracy_score(y[va], pred)),
                "f1_macro": float(f1_score(y[va], pred, average="macro")),
            }
        )
    f1 = np.array([f["f1_macro"] for f in folds])
    acc = np.array([f["accuracy"] for f in folds])
    return {
        "cv_f1_macro_mean": float(f1.mean()),
        "cv_f1_macro_std": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
        "cv_accuracy_mean": float(acc.mean()),
        "cv_accuracy_std": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
        "folds": folds,
    }


def extract_embeddings(
    df: pd.DataFrame, backbone: str, img_size: int, batch_size: int = 64, pretrained: bool = True
) -> np.ndarray:
    import timm
    import torch
    from PIL import Image

    from src.data.dataset import build_transforms

    model = timm.create_model(backbone, pretrained=pretrained, num_classes=0).eval()
    tf = build_transforms(img_size, train=False)
    feats = []
    with torch.no_grad():
        for i in range(0, len(df), batch_size):
            batch = torch.stack([tf(Image.open(ROOT / p).convert("RGB")) for p in df["path"].iloc[i : i + batch_size]])
            feats.append(model(batch).numpy())
    return np.concatenate(feats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    args = ap.parse_args()
    params = load_params(args.params)
    dp, cp, mp = params["data"], params["cv"], params["mlflow"]
    processed = ROOT / dp["processed_dir"]
    df = pd.concat([pd.read_csv(processed / "train.csv"), pd.read_csv(processed / "val.csv")])
    df = pd.concat(
        [g.sample(min(len(g), cp["max_per_class"]), random_state=cp["seed"]) for _, g in df.groupby("target")]
    )
    t0 = time.time()
    X = extract_embeddings(df, cp["backbone"], dp["img_size"], pretrained=cp.get("pretrained", True))
    res = cross_validate_features(X, df["target"].to_numpy(), cp["n_splits"], cp["C"], cp["seed"])
    res.update({"n_samples": len(df), "backbone": cp["backbone"], "duration_s": round(time.time() - t0, 1)})
    save_json(res, REPORTS_DIR / "cv_metrics.json")
    print(f"[cv] F1-macro = {res['cv_f1_macro_mean']:.4f} ± {res['cv_f1_macro_std']:.4f} ({cp['n_splits']} folds)")

    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(mp["experiment"])
    with mlflow.start_run(run_name="cv-baseline"):
        mlflow.set_tags({"stage": "baseline", "architecture": f"{cp['backbone']}+logreg", "group": "cross-validation"})
        mlflow.log_params({f"cv.{k}": v for k, v in cp.items()})
        mlflow.log_metrics({k: v for k, v in res.items() if isinstance(v, float)})
        for f in res["folds"]:
            mlflow.log_metric("fold_f1_macro", f["f1_macro"], step=f["fold"])
        mlflow.log_artifact(str(REPORTS_DIR / "cv_metrics.json"))


if __name__ == "__main__":
    main()
