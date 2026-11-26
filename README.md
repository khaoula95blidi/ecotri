# ♻️ EcoTri : tri intelligent des déchets par vision artificielle — système MLOps de bout en bout

EcoTri reconnaît les déchets sur une photo et indique le **bac de tri**. Il a deux modèles :
- un **classifieur CNN** (12 classes, ConvNeXt-T → ONNX INT8, explicabilité Grad-CAM) ;
- un **détecteur YOLO11** (plusieurs déchets par image, 7 classes de tri, ONNX).

Le projet couvre tout le cycle de vie MLOps du cahier des charges : versioning (Git + **DVC/MinIO**), pipeline reproductible (`dvc repro`), tracking + Model Registry (**MLflow** auto-hébergé), orchestration (**Prefect**), **CI/CD/CT** (GitHub Actions), environnements **dev / staging / prod**, déploiement Docker avec **rollback**, monitoring (**Prometheus + Grafana + Alertmanager**) et détection de dérive (**KS en ligne + Evidently**).

> Aucun service SaaS n'est requis : stockage, tracking et orchestration tournent dans `docker compose`.

## Démarrage rapide

```bash
git clone https://github.com/<user>/ecotri.git && cd ecotri
cp .env.example .env
docker compose --profile mlops up -d --build          # app + monitoring + MinIO + MLflow + Prefect
make setup && source .venv/bin/activate               # environnement Python (pipeline, tests)
export AWS_ACCESS_KEY_ID=ecotri AWS_SECRET_ACCESS_KEY=ecotri-secret MLFLOW_TRACKING_URI=http://localhost:5000
dvc pull            # données + artefacts depuis MinIO   (1re fois : bash scripts/download_data.sh && dvc push)
dvc repro           # tout le pipeline, une seule commande
make promote MODEL=classifier && make promote MODEL=detector
```

| Service | URL |
|---|---|
| Application (classification + détection) | http://localhost:8080 |
| API — Swagger / OpenAPI | http://localhost:8000/docs |
| MLflow (tracking + registre) | http://localhost:5000 |
| Prefect (flows, planification) | http://localhost:4200 |
| Grafana · Prometheus · Alertmanager | http://localhost:3000 · :9090 · :9093 |
| MinIO (remote DVC, artefacts MLflow) | http://localhost:9001 |

Vérifier toute la chaîne en quelques minutes, sans les vrais datasets : **`make smoke`** (données synthétiques → `dvc repro` → MLflow → API servie depuis le registre → Evidently, dans une copie isolée du repo).

## Architecture

Schémas et choix techniques détaillés : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```
             push / PR                       tag ou main
 GitHub ──► CI (lint, unit, intégration, ML, smoke pipeline) ──► CD (GHCR → staging → tests → prod, rollback)
   │                                                                          │
   │ data/*.dvc, params.yaml, dérive                                          ▼
   └──► CT ──► Prefect ──► dvc repro ──► MLflow Registry (@staging → @production) ──► API /admin/reload
                 ▲              │  ▲                                                     │
   Alertmanager ─┘   MinIO (DVC)┘  └ DVC cache                       logs JSONL ◄────────┤
        ▲                                                                 │              │ /metrics
        └──────────── Prometheus ◄────────────────────────────────────────┼──────────────┘
                          │                                               ▼
                       Grafana                                  Evidently (rapport de dérive)
```

## Pipeline DVC (`dvc.yaml` + `params.yaml`)

```
prepare ─┬─► cross_validate          (baseline : embeddings figés + régression logistique, k-fold stratifié)
         ├─► train ─► evaluate       (ONNX + INT8 statique, quality gate, Model Registry, référence de dérive)
         └─► train_bench@4 ─► benchmark   (MobileNetV3, ResNet-50, EfficientNetV2, ConvNeXt-T ; IC bootstrap, McNemar)
prepare_det ─► train_det (YOLO11) ─► evaluate_det   (mAP test, ONNX, parité NumPy, gate, registre)
```

| Commande | Effet |
|---|---|
| `dvc repro` | rejoue ce qui a changé (données, code, paramètres) |
| `dvc exp run -S train.loss=weighted_ce` / `dvc exp show` | ablations comparées |
| `dvc push` / `dvc pull` | artefacts vers / depuis MinIO (`-r local` : dossier local de secours) |
| `dvc metrics show` / `dvc plots show` | métriques et courbes versionnées |

## Ce qui est livré, point par point (cahier des charges MLOps)

| Étape du cahier | Implémentation | Fichiers |
|---|---|---|
| **1. Cadrage, repo Git** | métriques de succès (F1-macro ≥ 0,85, mAP50 ≥ 0,30, latence), branches protégées, `.gitignore`, arborescence `src/ tests/ notebooks/ configs/` | [`CONTRIBUTING.md`](CONTRIBUTING.md), `params.yaml > quality_gate` |
| **2. EDA, DVC, remote** | notebook EDA versionné ; validation + nettoyage reproductibles ; DVC avec remote **MinIO (S3)** et remote local | `notebooks/01_eda.ipynb`, `src/data/`, `.dvc/config` |
| **3. Modèles, MLflow, registre, CV** | baselines (logreg sur embeddings, MobileNetV3), CNN avancés, YOLO ; tracking MLflow ; registre avec alias `staging`/`production` ; **validation croisée stratifiée** | `src/models/`, `src/models/registry.py`, `src/models/cross_validate.py` |
| **4. Pipeline reproductible, Docker, tests** | `dvc.yaml` (9 étapes) + `params.yaml` ; Dockerfile d'entraînement ; tests unitaires données / features / modèle | `dvc.yaml`, `docker/train.Dockerfile`, `tests/unit/` |
| **5. API, Docker d'inférence, tests, Swagger** | FastAPI (`/predict`, `/detect`, `/explain`, `/admin/reload`…), image multi-stage sans poids ; tests d'intégration (endpoints, payload, latence) ; OpenAPI | `backend/`, `tests/integration/`, [`docs/API.md`](docs/API.md) |
| **6. Orchestration** | **Prefect** : flows ingestion, training, monitoring, CT ; planification (quotidien, horaire, hebdo) ; retries, timeouts, hooks d'échec | `src/pipelines/` |
| **7. CI/CD/CT** | CI à chaque push ; CD build → GHCR → **staging** → tests → **prod** ; CT sur nouvelles données, dérive ou planification ; environnements dev/staging/prod | `.github/workflows/`, `configs/environments/` |
| **8. Déploiement** | serveur Docker (VM cloud ou local), HTTPS Caddy, **registre Docker** (GHCR + `registry:2`), **rollback** automatique (image) et manuel (image ou modèle) | `deploy/`, [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) |
| **9. Monitoring, maintenance** | logs JSON + journal JSONL des prédictions ; métriques Prometheus ; dérive **KS en ligne + Evidently** ; alertes Prometheus/Alertmanager → CT ; procédure de réentraînement | `backend/app/`, `src/monitoring/`, `monitoring/`, [`docs/MONITORING.md`](docs/MONITORING.md) |

**Documentation** : architecture ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)), déploiement pas à pas ([`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)), API ([`docs/API.md`](docs/API.md) + Swagger), monitoring et rapport de performance ([`docs/MONITORING.md`](docs/MONITORING.md), rapport généré dans `reports/monitoring/monitoring_report.md`), scénario de démo ([`docs/DEMO.md`](docs/DEMO.md)).

## Données

| Dataset | Usage | Taille | Préparation |
|---|---|---|---|
| [Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) | classification, 12 classes | ~15 500 images, déséquilibré, doublons | images corrompues, doublons MD5 et conflits de labels retirés **avant** un split stratifié 70/15/15 ; validation anti-fuite |
| [TACO](http://tacodataset.org) ([Kaggle](https://www.kaggle.com/datasets/kneroma/tacotrashdataset)) | détection, 60 catégories → 7 classes de tri | ~1 500 photos, ~4 800 boîtes | orientation EXIF corrigée, COCO → YOLO, split par image ([`configs/detection_classes.yaml`](configs/detection_classes.yaml)) |

Nouvelles données : déposer `data/incoming/<classe>/*.jpg` → flow `continuous-training` (validation, dédoublonnage, `dvc add/push`, réentraînement).

## Modèles

| | Classifieur | Détecteur |
|---|---|---|
| Architecture | ConvNeXt-T (timm, ImageNet), benchmark vs MobileNetV3 / ResNet-50 / EfficientNetV2-S | YOLO11n (Ultralytics, COCO) |
| Entraînement | Focal Loss pondérée, MixUp/CutMix, RandAugment, warm-up tête gelée, early stopping | transfer learning, `imgsz=640`, early stopping |
| Service | ONNX Runtime **INT8 statique QDQ** (calibré sur la validation) | ONNX Runtime + letterbox/NMS **NumPy** (pas de PyTorch dans l'API) |
| Gate | F1-macro test ≥ 0,85, pas de régression > 0,005, INT8 ≤ 150 ms | mAP50 test ≥ 0,30, pas de régression > 0,01, ≤ 250 ms |

Les métriques réelles sont produites par `dvc repro` (`reports/metrics.json`, `reports/detection/metrics.json`) et visibles dans MLflow et dans le rapport de monitoring.

## Tests et qualité

```bash
pytest -v                                   # 74 tests : unitaires (tests/unit) + intégration (tests/integration)
make lint                                   # flake8, black, eslint, prettier
make smoke                                  # pipeline complet sur données synthétiques
python scripts/smoke_api.py --api http://localhost:8000      # tests post-déploiement
```

## Arborescence

```
configs/          environnements dev/staging/prod, classes de détection, paramètres du smoke test
src/              data/ · models/ (+ detection/, registry) · monitoring/ · pipelines/ (Prefect) · utils/
backend/          API FastAPI + Dockerfile d'inférence
frontend/         React 19 + TypeScript + Tailwind (classification, détection YOLO, vues MLOps)
tests/            unit/ · integration/
notebooks/        01_eda.ipynb · train_colab.ipynb
monitoring/       prometheus/ · alertmanager/ · grafana/
docker/           train.Dockerfile · mlflow.Dockerfile
deploy/           docker-compose.server.yml (staging + prod + plateforme) · Caddyfile · deploy.sh · rollback.sh
.github/workflows ci.yml · cd.yml · ct.yml
docs/             ARCHITECTURE · DEPLOYMENT · API · MONITORING · DEMO
scripts/          téléchargement des données, données synthétiques, simulations (dérive, nouvelles données), smoke tests
dvc.yaml · params.yaml · docker-compose.yml · Makefile
```

## Licences
Code du projet : usage pédagogique (TEK-UP). Ultralytics YOLO est distribué sous licence **AGPL-3.0** ; TACO sous CC BY 4.0 ; vérifier la licence du dataset Kaggle avant toute diffusion.
