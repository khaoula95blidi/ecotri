"""Rapport de dérive hors-ligne avec Evidently AI, à partir des prédictions loggées par l'API.

Données :
  - courant  : logs structurés JSONL de l'API (logs/predictions.jsonl) — descripteurs d'image,
               confiance et classe prédite de chaque requête /predict ;
  - référence : models/reference_stats.json (échantillon du train + confiances en validation).
Sorties : reports/monitoring/drift_report.html (rapport Evidently interactif) et
          reports/monitoring/drift_summary.json (part de colonnes en dérive, p-values) lu par
          le flow Prefect de monitoring pour décider d'un réentraînement.

Usage :
    python -m src.monitoring.drift_report
    python -m src.monitoring.drift_report --log logs/predictions.jsonl --window 500
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.common import MODELS_DIR, REPORTS_DIR, ROOT, load_json, load_params, save_json
from src.utils.image_stats import FEATURES

OUT_DIR = REPORTS_DIR / "monitoring"
DEFAULT_LOG = ROOT / "logs" / "predictions.jsonl"


def load_prediction_log(path: Path, window: int, endpoint: str = "/predict") -> pd.DataFrame:
    """Lit les N dernières prédictions réussies du log JSONL (lignes invalides ignorées)."""
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("event") == "prediction" and r.get("endpoint") == endpoint and r.get("features"):
                    rows.append(
                        {**r["features"], "confidence": r["confidence"], "predicted_class": r["predicted_class"]}
                    )
    return pd.DataFrame(rows[-window:])


def reference_frame(ref: dict, seed: int = 42) -> pd.DataFrame:
    """Construit la référence : descripteurs (train), confiances (val) et classes (distribution train)."""
    rng = np.random.default_rng(seed)
    feats = ref["features"]
    n = len(next(iter(feats.values())))
    df = pd.DataFrame({k: feats[k] for k in FEATURES if k in feats})
    conf = np.asarray(ref.get("confidence", []), float)
    df["confidence"] = rng.choice(conf, n, replace=True) if len(conf) else np.nan
    dist = ref.get("class_distribution") or {}
    if dist:
        labels, probs = list(dist), np.asarray(list(dist.values()), float)
        df["predicted_class"] = rng.choice(labels, n, p=probs / probs.sum())
    return df


def summarize(snapshot_dict: dict) -> dict:
    """Extrait du résultat Evidently la part de colonnes en dérive et la p-value par colonne."""
    summary = {"drift_share": None, "drifted_columns": None, "columns": {}}
    for m in snapshot_dict.get("metrics", []):
        name, value = m.get("metric_name", ""), m.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            summary["drift_share"] = float(value.get("share", 0.0))
            summary["drifted_columns"] = int(value.get("count", 0))
        elif name.startswith("ValueDrift"):
            col = m.get("config", {}).get("column") or name.split("column=")[-1].split(",")[0].rstrip(")")
            summary["columns"][col] = float(value) if isinstance(value, (int, float)) else value
    return summary


def run_drift_report(log_path: Path = DEFAULT_LOG, window: int = 500, min_samples: int = 50) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_path = MODELS_DIR / "reference_stats.json"
    base = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "log": str(log_path)}
    if not ref_path.exists():
        res = {**base, "status": "no_reference", "drift_detected": False}
        save_json(res, OUT_DIR / "drift_summary.json")
        return res
    current = load_prediction_log(log_path, window)
    if len(current) < min_samples:
        res = {**base, "status": "not_enough_data", "n_current": len(current), "drift_detected": False}
        save_json(res, OUT_DIR / "drift_summary.json")
        return res
    reference = reference_frame(load_json(ref_path))
    cols = [c for c in reference.columns if c in current.columns]
    snapshot = Report([DataDriftPreset()]).run(reference_data=reference[cols], current_data=current[cols])
    snapshot.save_html(str(OUT_DIR / "drift_report.html"))
    s = summarize(snapshot.dict())
    threshold = load_params()["monitoring"]["drift_share_threshold"]
    res = {
        **base,
        "status": "ok",
        "n_current": len(current),
        "n_reference": len(reference),
        "threshold": threshold,
        **s,
        "drift_detected": bool(s["drift_share"] is not None and s["drift_share"] >= threshold),
        "html": str((OUT_DIR / "drift_report.html").relative_to(ROOT)),
    }
    save_json(res, OUT_DIR / "drift_summary.json")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    mon = load_params()["monitoring"]
    ap.add_argument("--window", type=int, default=mon["window"])
    ap.add_argument("--min-samples", type=int, default=mon["min_current_samples"])
    args = ap.parse_args()
    res = run_drift_report(Path(args.log), args.window, args.min_samples)
    print(json.dumps({k: v for k, v in res.items() if k != "columns"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
