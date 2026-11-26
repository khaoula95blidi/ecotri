"""Génère le rapport de monitoring et de performance (livrable « Documentation » du cahier MLOps).

Sources : métriques hors-ligne (reports/*.json), quality gates, rapport de dérive Evidently,
et — si joignables — l'API (/monitoring/stats, /monitoring/drift) et Prometheus (latence p95,
débit, taux d'erreur, alertes actives). Sortie : reports/monitoring/monitoring_report.md

Usage :
    python -m src.monitoring.report
    python -m src.monitoring.report --api http://localhost:8000 --prometheus http://localhost:9090
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from src.utils.common import REPORTS_DIR, load_json

OUT = REPORTS_DIR / "monitoring" / "monitoring_report.md"

_RATE = "sum(rate({m}[15m]))"
PROM_QUERIES = {
    "Débit (req/s, 15 min)": _RATE.format(m='ecotri_http_requests_total{endpoint=~"/predict|/detect"}'),
    "Latence d'inférence p95 (ms)": "1000 * histogram_quantile(0.95, "
    "sum(rate(ecotri_inference_duration_seconds_bucket[15m])) by (le))",
    "Latence détection p95 (ms)": "1000 * histogram_quantile(0.95, "
    "sum(rate(ecotri_detection_duration_seconds_bucket[15m])) by (le))",
    "Taux d'erreur 5xx": _RATE.format(m='ecotri_http_requests_total{status=~"5.."}')
    + " / clamp_min("
    + _RATE.format(m="ecotri_http_requests_total")
    + ", 1e-9)",
    "Part de faible confiance": _RATE.format(m="ecotri_low_confidence_total")
    + " / clamp_min("
    + _RATE.format(m="ecotri_predictions_total")
    + ", 1e-9)",
}


def _get_json(url: str, timeout: float = 3.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def _load(path: Path):
    return load_json(path) if path.exists() else None


def _fmt(v, digits: int = 4) -> str:
    if v is None:
        return "—"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def _table(rows: list[tuple[str, str]], header=("Indicateur", "Valeur")) -> str:
    out = [f"| {header[0]} | {header[1]} |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(out)


def build_report(api: str | None = None, prometheus: str | None = None) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    parts = [f"# Rapport de monitoring et de performance — EcoTri\n\nGénéré le {now} (UTC).\n"]

    m = _load(REPORTS_DIR / "metrics.json")
    cv = _load(REPORTS_DIR / "cv_metrics.json")
    gate = _load(REPORTS_DIR / "gate.json")
    parts.append("## 1. Classifieur (12 classes) — performance hors-ligne\n")
    if m:
        rows = [
            ("Accuracy (test)", _fmt(m.get("test_accuracy"))),
            ("F1-macro (test)", _fmt(m.get("test_f1_macro"))),
            ("F1-macro ONNX INT8 (test)", _fmt(m.get("onnx_int8_test_f1_macro"))),
            (
                "Latence CPU FP32 / INT8 (ms)",
                f"{_fmt(m.get('onnx_fp32_latency_ms'), 1)} / {_fmt(m.get('onnx_int8_latency_ms'), 1)}",
            ),
            (
                "Modèle servi : latence CPU (ms) / F1-macro test",
                f"{_fmt(m.get('serving_latency_ms'), 1)} / {_fmt(m.get('serving_test_f1_macro'))}",
            ),
            (
                "Taille FP32 / INT8 (Mo)",
                f"{_fmt(m.get('onnx_fp32_size_mb'), 1)} / {_fmt(m.get('onnx_int8_size_mb'), 1)}",
            ),
        ]
        if cv:
            rows.append(("Baseline k-fold F1-macro", f"{cv['cv_f1_macro_mean']:.4f} ± {cv['cv_f1_macro_std']:.4f}"))
        if gate:
            rows.append(
                ("Quality gate", f"{'✅ passé' if gate['passed'] else '❌ refusé'} — {'; '.join(gate['reasons'])}")
            )
        parts.append(_table(rows))
    else:
        parts.append("_Pas encore de métriques : lancer `dvc repro evaluate`._")

    dm = _load(REPORTS_DIR / "detection" / "metrics.json")
    dgate = _load(REPORTS_DIR / "detection" / "gate.json")
    parts.append("\n## 2. Détecteur YOLO — performance hors-ligne\n")
    if dm:
        rows = [
            ("mAP50 (test)", _fmt(dm.get("test_map50"))),
            ("mAP50-95 (test)", _fmt(dm.get("test_map50_95"))),
            ("Précision / rappel", f"{_fmt(dm.get('test_precision'))} / {_fmt(dm.get('test_recall'))}"),
            ("Latence CPU ONNX (ms)", _fmt(dm.get("onnx_latency_ms"), 1)),
        ]
        rows += [(f"mAP50-95 « {k} »", _fmt(v)) for k, v in (dm.get("per_class_map50_95") or {}).items()]
        if dgate:
            rows.append(
                ("Quality gate", f"{'✅ passé' if dgate['passed'] else '❌ refusé'} — {'; '.join(dgate['reasons'])}")
            )
        parts.append(_table(rows))
    else:
        parts.append("_Pas encore de métriques : lancer `dvc repro evaluate_det`._")

    parts.append("\n## 3. Production (API)\n")
    stats = _get_json(f"{api}/monitoring/stats") if api else None
    if stats:
        parts.append(
            _table(
                [
                    ("Prédictions totales", str(stats["total_predictions"])),
                    ("Erreurs", str(stats["errors"])),
                    (
                        "Latence p50 / p95 (ms)",
                        f"{_fmt(stats['latency_p50_ms'], 1)} / {_fmt(stats['latency_p95_ms'], 1)}",
                    ),
                    ("Confiance moyenne", _fmt(stats["mean_confidence"])),
                    ("Part de faible confiance", _fmt(stats["low_confidence_rate"])),
                    ("TVD classes prédites vs train", _fmt(stats["distribution_shift"])),
                    ("Dérive en ligne (KS)", "OUI" if (stats.get("drift") or {}).get("drift_detected") else "non"),
                ]
            )
        )
    else:
        parts.append("_API non interrogée (option `--api`)._")

    if prometheus:
        rows = []
        for title, q in PROM_QUERIES.items():
            res = _get_json(f"{prometheus}/api/v1/query?query={urllib.parse.quote(q)}")
            val = None
            if res and res.get("data", {}).get("result"):
                try:
                    val = float(res["data"]["result"][0]["value"][1])
                except (ValueError, KeyError, IndexError):
                    val = None
            rows.append((title, _fmt(val, 3)))
        alerts = _get_json(f"{prometheus}/api/v1/alerts")
        active = [
            a["labels"]["alertname"]
            for a in (alerts or {}).get("data", {}).get("alerts", [])
            if a.get("state") == "firing"
        ]
        rows.append(("Alertes actives", ", ".join(active) or "aucune"))
        parts.append("\n### Prometheus\n\n" + _table(rows))

    drift = _load(REPORTS_DIR / "monitoring" / "drift_summary.json")
    parts.append("\n## 4. Dérive des données (Evidently AI)\n")
    if drift and drift.get("status") == "ok":
        rows = [
            ("Échantillon courant / référence", f"{drift['n_current']} / {drift['n_reference']}"),
            ("Part de colonnes en dérive", f"{_fmt(drift['drift_share'], 2)} (seuil {drift['threshold']})"),
            ("Décision", "🔁 réentraînement déclenché" if drift["drift_detected"] else "stable"),
        ]
        rows += [
            (f"p-value « {k} »", f"{v:.2e}" if isinstance(v, float) else str(v)) for k, v in drift["columns"].items()
        ]
        parts.append(_table(rows) + f"\n\nRapport interactif : `{drift['html']}`")
    else:
        parts.append(
            f"_Statut : {(drift or {}).get('status', 'non calculé')} — lancer `python -m src.monitoring.drift_report`._"
        )

    parts.append(
        "\n## 5. Procédure de réentraînement\n\n"
        "1. Déclencheurs : nouvelles données (`data/incoming/`), dérive (Evidently ou alerte Prometheus "
        "`InputDataDrift` → Alertmanager → webhook CT), planification hebdomadaire (Prefect), "
        "ou modification de `data/*.dvc` / `params.yaml` (GitHub Actions `ct.yml`).\n"
        "2. Flow Prefect `continuous-training` : ingestion → `dvc repro` → quality gate vs production.\n"
        "3. Gate passé → alias `staging` → API de staging rechargée → tests de fumée → alias `production`.\n"
        "4. Rollback : `python -m src.models.registry rollback --model classifier` puis `POST /admin/reload`.\n"
    )
    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api")
    ap.add_argument("--prometheus")
    args = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build_report(args.api, args.prometheus), encoding="utf-8")
    print(f"Rapport écrit : {OUT}")


if __name__ == "__main__":
    main()
