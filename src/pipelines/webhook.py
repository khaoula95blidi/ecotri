"""Récepteur de webhooks Alertmanager -> déclenchement du Continuous Training (service `ct-webhook`).

Prometheus évalue les règles de dérive (InputDataDrift, ConfidenceDrift, PredictionDistributionShift),
Alertmanager les route vers POST /alertmanager. On lance alors le déploiement Prefect
`continuous-training/ct-on-demand` (et, si configuré, un `repository_dispatch` GitHub pour le
workflow ct.yml). Un délai de garde (ECOTRI_CT_COOLDOWN_H, 6 h par défaut) évite de relancer un
entraînement à chaque répétition de l'alerte.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request

from fastapi import FastAPI
from pydantic import BaseModel

DRIFT_ALERTS = {"InputDataDrift", "ConfidenceDrift", "PredictionDistributionShift"}
COOLDOWN_S = float(os.getenv("ECOTRI_CT_COOLDOWN_H", "6")) * 3600

app = FastAPI(title="EcoTri CT webhook")
state = {"last_trigger": 0.0, "triggers": 0}


class Alert(BaseModel):
    status: str
    labels: dict[str, str] = {}
    annotations: dict[str, str] = {}


class AlertmanagerPayload(BaseModel):
    status: str
    alerts: list[Alert] = []


def drift_alerts(payload: AlertmanagerPayload) -> list[str]:
    return sorted({a.labels.get("alertname", "") for a in payload.alerts if a.status == "firing"} & DRIFT_ALERTS)


def github_dispatch(reason: str) -> None:
    repo, token = os.getenv("GITHUB_REPOSITORY"), os.getenv("GITHUB_TOKEN")
    if not (repo and token):
        return
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/dispatches",
        data=json.dumps({"event_type": "retrain", "client_payload": {"reason": reason}}).encode(),
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        method="POST",
    )
    urllib.request.urlopen(req, timeout=10)


def trigger(reason: str) -> str:
    from prefect.deployments import run_deployment

    run = run_deployment("continuous-training/ct-on-demand", parameters={"reason": reason}, timeout=0)
    try:
        github_dispatch(reason)
    except Exception as e:
        print(f"repository_dispatch impossible : {e}")
    return str(getattr(run, "id", run))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **state}


@app.post("/alertmanager")
def alertmanager(payload: AlertmanagerPayload) -> dict:
    names = drift_alerts(payload)
    if not names:
        return {"triggered": False, "reason": "aucune alerte de dérive active"}
    if time.time() - state["last_trigger"] < COOLDOWN_S:
        return {"triggered": False, "reason": "délai de garde actif", "alerts": names}
    run_id = trigger("drift:" + ",".join(names))
    state["last_trigger"], state["triggers"] = time.time(), state["triggers"] + 1
    return {"triggered": True, "alerts": names, "flow_run": run_id}
