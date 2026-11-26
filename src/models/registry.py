"""MLflow Model Registry : quality gate, promotion, rollback et téléchargement du bundle de service.

Cycle de vie d'un modèle (classifieur `ecotri-classifier` et détecteur `ecotri-detector`) :
    entraînement -> nouvelle version enregistrée -> quality gate
        -> alias "staging"    (API de staging rechargée, tests de fumée)
        -> alias "production" (manuel, ou automatique en CT si le gate est passé)
    rollback : l'alias "production" revient à la version précédente (tag `previous_production`).

Les API de staging et de production chargent le modèle pointé par leur alias
(ECOTRI_MODEL_SOURCE=mlflow) : promouvoir ou revenir en arrière ne demande aucun rebuild d'image.

Usage :
    python -m src.models.registry status   --model classifier
    python -m src.models.registry promote  --model classifier --version 7 --alias production
    python -m src.models.registry promote  --model detector --from-alias staging --alias production
    python -m src.models.registry rollback --model classifier
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from src.utils.common import ROOT, load_params

SERVING_ARTIFACTS = {"classifier": "serving", "detector": "serving_det"}


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    candidate: float | None = None
    production: float | None = None

    def as_dict(self) -> dict:
        return {"passed": self.passed, "reasons": self.reasons, "candidate": self.candidate, "production": self.production}


def quality_gate(candidate: dict, production: dict | None, gate: dict, latency_key: str | None = None) -> GateResult:
    """Décide si un modèle candidat peut être promu.

    candidate / production : métriques (dict) ; gate : {metric, min_value, max_regression, max_latency_ms}.
    Règles : seuil absolu, pas de régression au-delà de la tolérance vs production, budget de latence.
    """
    metric = gate["metric"]
    res = GateResult(passed=True)
    value = candidate.get(metric)
    res.candidate = value
    if value is None:
        return GateResult(False, [f"métrique {metric} absente du candidat"])
    if value < gate["min_value"]:
        res.passed = False
        res.reasons.append(f"{metric}={value:.4f} < seuil {gate['min_value']}")
    if production and production.get(metric) is not None:
        res.production = production[metric]
        if value < production[metric] - gate.get("max_regression", 0.0):
            res.passed = False
            res.reasons.append(f"régression : {metric}={value:.4f} vs production {production[metric]:.4f}")
    if latency_key and gate.get("max_latency_ms") and candidate.get(latency_key) is not None:
        if candidate[latency_key] > gate["max_latency_ms"]:
            res.passed = False
            res.reasons.append(f"latence {candidate[latency_key]:.1f} ms > {gate['max_latency_ms']} ms")
    if res.passed:
        res.reasons.append("toutes les règles du quality gate sont respectées")
    return res


# --------------------------------------------------------------------------- #
# Accès au registre (import paresseux de mlflow : la logique du gate reste testable sans serveur)
# --------------------------------------------------------------------------- #
def tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")


def client():
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    return mlflow.MlflowClient()


def registered_name(model: str, params: dict | None = None) -> str:
    mp = (params or load_params())["mlflow"]
    return mp["registered_model"] if model == "classifier" else mp["detection_registered_model"]


def version_for_alias(name: str, alias: str):
    try:
        return client().get_model_version_by_alias(name, alias)
    except Exception:
        return None


def metrics_for_alias(name: str, alias: str) -> dict | None:
    mv = version_for_alias(name, alias)
    if mv is None or not mv.run_id:
        return None
    return dict(client().get_run(mv.run_id).data.metrics)


def promote(name: str, version: str | int, alias: str) -> None:
    """Pose l'alias sur la version et mémorise l'ancienne cible (pour le rollback)."""
    c = client()
    previous = version_for_alias(name, alias)
    if previous is not None and str(previous.version) != str(version):
        c.set_registered_model_tag(name, f"previous_{alias}", str(previous.version))
    c.set_registered_model_alias(name, alias, str(version))
    c.set_model_version_tag(name, str(version), f"promoted_{alias}", "true")
    print(f"[registry] {name} v{version} -> @{alias} (précédente : {previous.version if previous else '—'})")


def rollback(name: str, alias: str = "production") -> str:
    c = client()
    prev = c.get_registered_model(name).tags.get(f"previous_{alias}")
    if not prev:
        raise SystemExit(f"Aucune version précédente mémorisée pour {name}@{alias}")
    current = version_for_alias(name, alias)
    c.set_registered_model_alias(name, alias, prev)
    if current is not None:
        c.set_registered_model_tag(name, f"previous_{alias}", str(current.version))
        c.set_model_version_tag(name, str(current.version), "rolled_back", "true")
    print(f"[registry] rollback {name}@{alias} -> v{prev}")
    return prev


def download_serving_bundle(model: str, name: str, alias: str, dst: Path) -> tuple[Path, str]:
    """Télécharge le bundle de service (onnx + metadata + référence de dérive) de name@alias."""
    import mlflow

    mv = version_for_alias(name, alias)
    if mv is None:
        raise RuntimeError(f"Aucune version {name}@{alias} dans le registre ({tracking_uri()})")
    dst.mkdir(parents=True, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path=SERVING_ARTIFACTS[model], dst_path=str(dst), tracking_uri=tracking_uri()
    )
    return Path(local), str(mv.version)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["status", "promote", "rollback"])
    ap.add_argument("--model", choices=["classifier", "detector"], default="classifier")
    ap.add_argument("--version")
    ap.add_argument("--from-alias", help="promouvoir la version pointée par cet alias")
    ap.add_argument("--alias", default="production")
    args = ap.parse_args()
    name = registered_name(args.model)
    if args.action == "status":
        for alias in ("staging", "production"):
            mv = version_for_alias(name, alias)
            print(f"{name}@{alias}: {'v' + str(mv.version) if mv else '—'}")
    elif args.action == "promote":
        version = args.version
        if args.from_alias:
            mv = version_for_alias(name, args.from_alias)
            if mv is None:
                raise SystemExit(f"{name}@{args.from_alias} introuvable")
            version = mv.version
        if not version:
            raise SystemExit("--version ou --from-alias requis")
        promote(name, version, args.alias)
    else:
        rollback(name, args.alias)


if __name__ == "__main__":
    main()
