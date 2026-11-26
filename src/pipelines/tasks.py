"""Tâches Prefect réutilisables (commandes DVC/Git, appels API, notifications).

Chaque tâche a des retries / timeouts adaptés : un `dvc push` qui échoue sur une coupure réseau
est retenté, un entraînement trop long est interrompu au lieu de bloquer le worker.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from pathlib import Path

from prefect import get_run_logger, task

from src.utils.common import ROOT, load_json


def _remote() -> list[str]:
    """Remote DVC à utiliser (ECOTRI_DVC_REMOTE, ex. minio-docker dans docker-compose)."""
    r = os.getenv("ECOTRI_DVC_REMOTE")
    return ["-r", r] if r else []


def sh(cmd: list[str], timeout: int | None = None, check: bool = True) -> subprocess.CompletedProcess:
    """Lance une commande depuis la racine du repo et remonte sa sortie dans les logs Prefect."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    for line in (proc.stdout + proc.stderr).strip().splitlines()[-40:]:
        logger.info(line)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Commande en échec ({proc.returncode}) : {' '.join(cmd)}")
    return proc


@task(retries=2, retry_delay_seconds=30)
def dvc_pull(targets: list[str] | None = None) -> bool:
    """Récupère données et artefacts depuis le remote DVC (absence tolérée au premier lancement)."""
    proc = sh(["dvc", "pull", *_remote(), *(targets or [])], timeout=3600, check=False)
    if proc.returncode != 0:
        get_run_logger().warning("dvc pull incomplet : les étapes manquantes seront recalculées par dvc repro")
    return proc.returncode == 0


@task(timeout_seconds=6 * 3600)
def dvc_repro(stages: list[str]) -> None:
    sh(["dvc", "repro", *stages], timeout=6 * 3600)


@task(retries=3, retry_delay_seconds=60)
def dvc_push() -> None:
    sh(["dvc", "push", *_remote()], timeout=3600)


@task
def dvc_add(path: str) -> None:
    sh(["dvc", "add", path], timeout=3600)


@task(retries=1)
def git_commit(paths: list[str], message: str) -> None:
    """Commit (et push si ECOTRI_GIT_PUSH=1) des fichiers .dvc / dvc.lock : traçabilité Git <-> données."""
    if os.getenv("ECOTRI_GIT_COMMIT", "0") != "1":
        get_run_logger().info("ECOTRI_GIT_COMMIT != 1 : commit Git ignoré")
        return
    sh(["git", "add", *paths])
    if sh(["git", "diff", "--cached", "--quiet"], check=False).returncode == 0:
        return
    sh(["git", "commit", "-m", message])
    if os.getenv("ECOTRI_GIT_PUSH", "0") == "1":
        sh(["git", "push"], timeout=300)


@task
def read_json(path: str) -> dict | None:
    p = ROOT / path
    return load_json(p) if p.exists() else None


def _http(method: str, url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 30):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
        return r.status, (json.loads(body) if body and r.headers.get_content_type() == "application/json" else body)


@task(retries=5, retry_delay_seconds=10)
def reload_api(api_url: str | None) -> dict | None:
    """Demande à une API de recharger son modèle (après changement d'alias dans le registre)."""
    if not api_url:
        get_run_logger().info("Pas d'URL d'API : rechargement ignoré")
        return None
    token = os.getenv("ECOTRI_ADMIN_TOKEN", "")
    status, body = _http("POST", f"{api_url}/admin/reload", headers={"X-Admin-Token": token})
    get_run_logger().info("Rechargement %s -> %s %s", api_url, status, body)
    return body


@task(retries=5, retry_delay_seconds=10)
def smoke_test(api_url: str | None, image: str | None = None) -> bool:
    """/health doit indiquer un modèle chargé et /predict doit répondre sur une image d'exemple."""
    if not api_url:
        return True
    status, health = _http("GET", f"{api_url}/health")
    if status != 200 or not health.get("model_loaded"):
        raise RuntimeError(f"Smoke test KO : {health}")
    img = Path(image) if image else next((ROOT / "frontend" / "public" / "samples").glob("*.jpg"), None)
    if img and img.exists():
        boundary = "ecotriboundary"
        body = (
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{img.name}"\r\n'
                "Content-Type: image/jpeg\r\n\r\n"
            ).encode()
            + img.read_bytes()
            + f"\r\n--{boundary}--\r\n".encode()
        )
        status, pred = _http(
            "POST",
            f"{api_url}/predict",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        if status != 200:
            raise RuntimeError(f"Smoke test /predict KO : {status}")
        get_run_logger().info("Smoke test OK : %s (%.2f)", pred["predicted_class"], pred["confidence"])
    return True


@task
def get_json_url(url: str) -> dict | None:
    try:
        return _http("GET", url, timeout=10)[1]
    except Exception as e:
        get_run_logger().warning("GET %s impossible : %s", url, e)
        return None


def notify(flow, flow_run, state) -> None:
    """Hook d'échec/succès : log + webhook optionnel (Slack, Discord, Teams via NOTIFY_WEBHOOK_URL)."""
    msg = f"[EcoTri] flow '{flow.name}' run '{flow_run.name}' -> {state.name}"
    print(msg)
    url = os.getenv("NOTIFY_WEBHOOK_URL")
    if url:
        try:
            _http(
                "POST",
                url,
                data=json.dumps({"text": msg, "content": msg}).encode(),
                headers={"Content-Type": "application/json"},
            )
        except Exception as e:  # la notification ne doit jamais faire échouer le flow
            print(f"notification impossible : {e}")
