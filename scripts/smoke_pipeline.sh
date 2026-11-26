#!/usr/bin/env bash
# Test de fumée de bout en bout du pipeline MLOps, sur données synthétiques, dans une COPIE du repo :
#   données -> dvc add -> dvc repro (prepare, CV, train, evaluate, prepare_det, train_det, evaluate_det)
#   -> MLflow (tracking + Model Registry + alias) -> API servie depuis le registre -> rapport Evidently.
# Ne touche ni à vos données, ni à vos modèles, ni à votre MLflow. Durée : ~5-10 min sur CPU.
#   bash scripts/smoke_pipeline.sh            # garde le dossier de travail pour inspection
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${SMOKE_DIR:-$(mktemp -d /tmp/ecotri-smoke-XXXX)}"
echo ">> Copie du repo dans $WORK"
mkdir -p "$WORK"
tar -C "$SRC" --exclude=./.git --exclude=./data --exclude=./models --exclude=./mlruns --exclude=./mlflow.db \
    --exclude=./frontend/node_modules --exclude=./runs --exclude=./.model_cache --exclude=./logs -cf - . | tar -C "$WORK" -xf -
cd "$WORK"
mkdir -p models data/raw logs
cp configs/params.smoke.yaml params.yaml
git init -q && git config user.email smoke@ecotri && git config user.name smoke
dvc config core.remote local && dvc config core.autostage true
export MLFLOW_TRACKING_URI="sqlite:///$WORK/mlflow.db" MLFLOW_DISABLE_AGENT_HINT=1 YOLO_OFFLINE=1
export ECOTRI_GIT_COMMIT=0

echo ">> Données synthétiques + versioning DVC"
python scripts/make_synthetic_data.py --root . --n 30
rm -f data/raw/*.dvc
dvc add -q data/raw/garbage_classification data/raw/taco

echo ">> Pipeline DVC complet (hors benchmark)"
dvc repro cross_validate evaluate evaluate_det
dvc push -q
cat reports/gate.json reports/detection/gate.json

echo ">> Registre MLflow"
python -m src.models.registry status --model classifier
python -m src.models.registry status --model detector
python -m src.models.registry promote --model classifier --from-alias staging --alias production
python -m src.models.registry promote --model detector --from-alias staging --alias production

echo ">> API servie depuis le registre (alias production) + prédictions + détection"
python - <<'EOF'
import io, os, glob
os.environ.update(ECOTRI_MODEL_SOURCE="mlflow", ECOTRI_MODEL_ALIAS="production",
                  ECOTRI_PREDICTION_LOG="logs/predictions.jsonl", ECOTRI_ADMIN_TOKEN="smoke",
                  ECOTRI_MODEL_CACHE_DIR=".model_cache")
from fastapi.testclient import TestClient
from backend.app.main import app
with TestClient(app) as c:
    h = c.get("/health").json(); print(h)
    assert h["model_loaded"] and h["detector_loaded"], h
    for p in sorted(glob.glob("data/raw/garbage_classification/*/*.png"))[::3]:
        r = c.post("/predict", files={"file": (p, open(p, "rb").read(), "image/png")}); assert r.status_code == 200, r.text
    p = sorted(glob.glob("data/raw/taco/batch_1/*.jpg"))[0]
    r = c.post("/detect", files={"file": (p, open(p, "rb").read(), "image/jpeg")}); assert r.status_code == 200, r.text
    print("detect:", r.json()["count"], "objets")
    assert c.post("/admin/reload", headers={"X-Admin-Token": "smoke"}).status_code == 200
    print(c.get("/monitoring/drift").json()["window_size"], "prédictions dans la fenêtre de dérive")
EOF

echo ">> Monitoring hors-ligne (Evidently) + rapport"
python -m src.monitoring.drift_report --min-samples 10
python -m src.monitoring.report
echo ">> OK — test de fumée réussi ($WORK)"
