"""Flows Prefect : ingestion, entraînement (pipeline DVC), monitoring de dérive et Continuous Training.

    ingestion            data/incoming -> validation -> data/raw -> dvc add/push -> commit .dvc
    training             dvc pull -> dvc repro (classifieur et/ou détecteur) -> quality gate
                         -> staging (rechargement + smoke test) -> production (si auto_promote)
    drift-monitoring     dérive en ligne (API) + rapport Evidently (logs JSONL) + rapport de monitoring
                         -> déclenche continuous-training si dérive
    continuous-training  ingestion puis training si nouvelles données, dérive ou planification

Exécution locale (sans serveur) : python -m src.pipelines.flows training --model classifier
Déploiements planifiés : python -m src.pipelines.serve (UI Prefect : http://localhost:4200)
"""

from __future__ import annotations

import argparse
import os

from prefect import flow, get_run_logger, task

from src.models.registry import promote, registered_name, version_for_alias
from src.pipelines.tasks import (
    dvc_add,
    dvc_pull,
    dvc_push,
    dvc_repro,
    get_json_url,
    git_commit,
    notify,
    read_json,
    reload_api,
    smoke_test,
)
from src.utils.common import ROOT, load_params

STAGING_API = os.getenv("ECOTRI_STAGING_API")  # ex. http://backend-staging:8000
PROD_API = os.getenv("ECOTRI_PROD_API")  # ex. http://backend-prod:8000

PIPELINES = {
    "classifier": {"stages": ["cross_validate", "evaluate"], "gate": "reports/gate.json"},
    "detector": {"stages": ["evaluate_det"], "gate": "reports/detection/gate.json"},
}


# --------------------------------------------------------------------------- #
@task(retries=1)
def ingest_task(incoming: str) -> dict:
    from pathlib import Path

    from src.data.ingest import ingest

    raw = ROOT / load_params()["data"]["raw_dir"]
    rep = ingest(Path(ROOT / incoming), raw)
    get_run_logger().info(
        "Ingestion : %s acceptées, %s doublons, %s rejetées", rep["accepted"], rep["duplicates"], rep["rejected_count"]
    )
    return rep


@flow(name="ingestion", on_failure=[notify], log_prints=True)
def ingestion_flow(incoming: str = "data/incoming", push: bool = True) -> dict:
    """Valide et versionne un nouveau lot d'images étiquetées."""
    report = ingest_task(incoming)
    if report["accepted"] > 0:
        raw_dir = load_params()["data"]["raw_dir"]
        dvc_add(raw_dir)
        if push:
            dvc_push()
        git_commit([f"{raw_dir}.dvc"], f"data: ingestion de {report['accepted']} images ({report['timestamp']})")
    return report


# --------------------------------------------------------------------------- #
@flow(name="training", on_failure=[notify], on_completion=[notify], log_prints=True)
def training_flow(model: str = "classifier", auto_promote: bool = True, push: bool = True) -> dict:
    """Ré-entraîne via le pipeline DVC puis promeut staging -> production si le quality gate passe."""
    logger = get_run_logger()
    models = list(PIPELINES) if model == "all" else [model]
    dvc_pull()
    results = {}
    for m in models:
        cfg = PIPELINES[m]
        dvc_repro(cfg["stages"])
        gate = read_json(cfg["gate"]) or {"passed": False, "reasons": ["gate.json absent"]}
        results[m] = gate
        logger.info("Quality gate %s : %s", m, gate)
        if not gate.get("passed") or gate.get("registered_version") is None:
            logger.warning("%s : modèle candidat NON promu (%s)", m, gate.get("reasons"))
            continue
        # evaluate a déjà posé l'alias "staging" -> on vérifie le staging avant la production
        reload_api(STAGING_API)
        smoke_test(STAGING_API)
        if auto_promote:
            name = registered_name(m)
            promote(name, gate["registered_version"], "production")
            reload_api(PROD_API)
            smoke_test(PROD_API)
            results[m]["promoted_to_production"] = True
    if push:
        dvc_push()
        git_commit(["dvc.lock"], f"train: réentraînement automatique ({', '.join(models)})")
    return results


# --------------------------------------------------------------------------- #
@task
def evidently_task() -> dict:
    from src.monitoring.drift_report import run_drift_report

    mon = load_params()["monitoring"]
    log = os.getenv("ECOTRI_PREDICTION_LOG", str(ROOT / "logs" / "predictions.jsonl"))
    from pathlib import Path

    return run_drift_report(Path(log), mon["window"], mon["min_current_samples"])


@task
def report_task(api: str | None) -> str:
    from src.monitoring.report import OUT, build_report

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build_report(api, os.getenv("PROMETHEUS_URL")), encoding="utf-8")
    return str(OUT)


@flow(name="drift-monitoring", on_failure=[notify], log_prints=True)
def monitoring_flow(api_url: str | None = None, trigger_retrain: bool = True) -> dict:
    """Combine la dérive en ligne (KS de l'API) et le rapport Evidently ; déclenche le CT si dérive."""
    logger = get_run_logger()
    api = api_url or PROD_API
    online = get_json_url(f"{api}/monitoring/drift") if api else None
    offline = evidently_task()
    report_task(api)
    drift = bool((online or {}).get("drift_detected")) or bool(offline.get("drift_detected"))
    logger.info(
        "Dérive en ligne=%s | Evidently=%s (part=%s)",
        (online or {}).get("drift_detected"),
        offline.get("drift_detected"),
        offline.get("drift_share"),
    )
    if drift and trigger_retrain:
        trigger_ct("drift")
    return {"online": online, "evidently": offline, "drift": drift}


def trigger_ct(reason: str) -> None:
    """Lance le déploiement CT (asynchrone) ; à défaut de serveur Prefect, exécute le flow directement."""
    try:
        from prefect.deployments import run_deployment

        run_deployment("continuous-training/ct-on-demand", parameters={"reason": reason}, timeout=0)
    except Exception as e:
        print(f"Déploiement CT indisponible ({e}) : exécution directe")
        continuous_training_flow(reason=reason)


# --------------------------------------------------------------------------- #
@flow(name="continuous-training", on_failure=[notify], log_prints=True)
def continuous_training_flow(reason: str = "schedule", model: str = "classifier", auto_promote: bool = True) -> dict:
    """CT : nouvelles données -> réentraînement ; dérive / planification / manuel -> réentraînement."""
    logger = get_run_logger()
    ing = ingestion_flow()
    if ing["accepted"] == 0 and reason == "new-data":
        logger.info("Aucune nouvelle donnée : pas de réentraînement")
        return {"ingestion": ing, "training": None}
    logger.info("Réentraînement déclenché (raison : %s, nouvelles images : %s)", reason, ing["accepted"])
    return {"ingestion": ing, "training": training_flow(model=model, auto_promote=auto_promote)}


@flow(name="model-status", log_prints=True)
def status_flow() -> dict:
    out = {}
    for m in PIPELINES:
        name = registered_name(m)
        out[m] = {a: getattr(version_for_alias(name, a), "version", None) for a in ("staging", "production")}
    print(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("flow", choices=["ingestion", "training", "monitoring", "ct", "status"])
    ap.add_argument("--model", default="classifier", choices=["classifier", "detector", "all"])
    ap.add_argument("--api")
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()
    if args.flow == "ingestion":
        ingestion_flow(push=not args.no_push)
    elif args.flow == "training":
        training_flow(model=args.model, auto_promote=not args.no_promote, push=not args.no_push)
    elif args.flow == "monitoring":
        monitoring_flow(api_url=args.api)
    elif args.flow == "ct":
        continuous_training_flow(reason="manual", model=args.model, auto_promote=not args.no_promote)
    else:
        status_flow()


if __name__ == "__main__":
    main()
