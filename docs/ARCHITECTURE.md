# Architecture du système EcoTri

EcoTri reconnaît les déchets ménagers sur une photo et indique le bac de tri. Deux modèles cohabitent :

| Modèle | Tâche | Données | Sortie | Métrique principale |
|---|---|---|---|---|
| **Classifieur** CNN (ConvNeXt-T, ONNX INT8) | 1 objet par image, 12 classes | Garbage Classification (~15 500 images) | classe, confiance, bac, top-5, Grad-CAM | F1-macro (déséquilibre) |
| **Détecteur YOLO11** (ONNX) | N objets par image, 7 classes de tri | TACO (~1 500 photos annotées COCO) | boîtes + classe + bac pour chaque objet | mAP50 / mAP50-95 |

## Vue d'ensemble

```mermaid
flowchart LR
  subgraph DEV["Développement"]
    GIT[(GitHub<br/>code, .dvc, dvc.lock)]
    NB[Notebooks<br/>EDA, Colab GPU]
  end

  subgraph PLATFORM["Plateforme MLOps (docker compose --profile mlops / serveur)"]
    MINIO[(MinIO S3<br/>remote DVC + artefacts MLflow)]
    PG[(PostgreSQL<br/>métadonnées MLflow)]
    MLF[MLflow<br/>tracking + Model Registry]
    PREF[Prefect server<br/>UI, planification]
    WRK[Prefect worker<br/>flows : ingestion, training,<br/>monitoring, CT]
    HOOK[Webhook CT]
  end

  subgraph PIPE["Pipeline DVC (dvc repro)"]
    P1[prepare] --> P2[train] --> P3[evaluate<br/>ONNX INT8, gate, registre]
    P1 --> CV[cross_validate]
    P1 --> TB[train_bench x4] --> BM[benchmark]
    D1[prepare_det] --> D2[train_det YOLO] --> D3[evaluate_det<br/>ONNX, gate, registre]
  end

  subgraph SERVE["Service (staging / prod)"]
    API[FastAPI<br/>/predict /detect /explain<br/>/admin/reload /metrics]
    FE[React + Nginx]
    LOG[(Logs JSONL<br/>prédictions)]
  end

  subgraph MON["Monitoring"]
    PROM[Prometheus<br/>règles d'alerte]
    AM[Alertmanager]
    GRAF[Grafana]
    EVI[Evidently<br/>rapport de dérive]
  end

  subgraph CICD["GitHub Actions"]
    CI[CI : lint, tests unitaires,<br/>intégration, smoke pipeline]
    CD[CD : build -> GHCR -> staging<br/>-> tests -> prod, rollback]
    CT[CT : réentraînement]
  end

  GIT --> CI --> CD
  NB --> MLF
  PIPE <-->|dvc pull / push| MINIO
  PIPE -->|runs, métriques,<br/>versions + alias| MLF
  MLF --- PG
  MLF --- MINIO
  WRK -->|dvc repro| PIPE
  PREF --- WRK
  MLF -->|bundle @staging / @production| API
  FE -->|/api| API
  API --> LOG --> EVI
  API -->|/metrics| PROM --> AM -->|dérive| HOOK --> PREF
  PROM --> GRAF
  EVI --> WRK
  GIT -->|push data/*.dvc,<br/>params.yaml| CT --> PREF
  CD -->|ssh deploy.sh| SERVE
```

## Cycle de vie d'un modèle

```mermaid
sequenceDiagram
  autonumber
  participant D as Données (data/incoming)
  participant F as Flow Prefect CT
  participant V as DVC + MinIO
  participant M as MLflow Registry
  participant S as API staging
  participant P as API prod
  D->>F: nouvelles images / alerte de dérive / planification
  F->>V: validation, dédoublonnage, dvc add + push
  F->>F: dvc repro (prepare → train → evaluate)
  F->>M: nouvelle version + métriques + bundle "serving/"
  F->>F: quality gate (seuil, non-régression vs @production, latence)
  alt gate passé
    F->>M: alias @staging
    F->>S: POST /admin/reload + smoke test
    F->>M: alias @production (tag previous_production mémorisé)
    F->>P: POST /admin/reload + smoke test
  else gate refusé
    F-->>F: modèle conservé dans le registre, non promu
  end
  Note over M,P: Rollback = alias @production -> version précédente + reload
```

## Choix techniques

| Besoin du cahier | Choix | Pourquoi |
|---|---|---|
| Versioning données/artefacts | **DVC + MinIO** (S3 auto-hébergé) ; remote `local` de secours | Pas de dépendance à un SaaS ; même API S3 qu'AWS ; le bucket est versionné |
| Pipeline reproductible | `dvc.yaml` + `params.yaml` (9 étapes) | Cache par étape, `dvc repro` = une seule commande, `dvc exp` pour les ablations |
| Tracking + registre | **MLflow** auto-hébergé (PostgreSQL + MinIO, `--serve-artifacts`) | Les clients (Colab, CI, API) n'ont besoin d'aucune clé S3 ; alias `staging`/`production` |
| Découplage image ↔ modèle | Bundle de service par version (`serving/`, `serving_det/`) chargé par alias | Promotion et rollback de modèle **sans rebuild ni redéploiement** (`/admin/reload`) |
| Orchestration | **Prefect 3** (`serve`, retries, timeouts, hooks) | Python natif, UI, planification cron, déclenchement par API (webhook, GitHub) |
| Détection multi-objets | **YOLO11n** (Ultralytics) exporté en ONNX, post-traitement NumPy | Pas de PyTorch dans l'API ; parité vérifiée vs Ultralytics à l'évaluation |
| Validation croisée | k-fold stratifié sur embeddings figés + régression logistique | Mesure de variance sans k fine-tunings GPU ; baseline de référence |
| Environnements | `configs/environments/{dev,staging,prod}.env` | Même image partout ; seule la configuration change (source et alias du modèle) |
| Registre Docker | **GHCR** (CD) ; `registry:2` local (profil `registry`) | Images taguées par SHA → rollback d'application déterministe |
| Monitoring en ligne | Prometheus (métriques + KS par fenêtre glissante) + Grafana | Temps réel, alertes |
| Dérive hors-ligne | **Evidently** sur les logs JSONL vs référence d'entraînement | Rapport HTML lisible, part de colonnes en dérive → décision de CT |
| Alertes → action | Alertmanager → webhook CT → Prefect (+ `repository_dispatch` GitHub) | Boucle fermée : dérive détectée = réentraînement, avec délai de garde |

## Arborescence

```
configs/                 environnements dev/staging/prod, classes de détection, params du test de fumée
src/data/                dataset.py (prepare), validation.py, ingest.py, detection.py (TACO -> YOLO)
src/models/              train, evaluate, benchmark, cross_validate, registry (gate/promotion/rollback)
src/models/detection/    train_yolo.py, evaluate_yolo.py
src/monitoring/          drift_report.py (Evidently), report.py (rapport markdown)
src/pipelines/           flows.py, tasks.py, serve.py (déploiements Prefect), webhook.py (Alertmanager -> CT)
src/utils/               preprocessing, gradcam, image_stats, yolo (letterbox + NMS NumPy)
backend/app/             FastAPI : main, inference, detection, model_loader, drift, metrics, logging_utils
tests/unit/              données, features, modèle (gate, registre, CV, losses), monitoring hors-ligne
tests/integration/       API (endpoints, payloads, latence, détection, admin, registre MLflow)
frontend/                React 19 + TS + Tailwind (classification, détection YOLO, MLOps)
monitoring/              Prometheus (local + serveur), règles d'alerte, Alertmanager, Grafana
docker/                  train.Dockerfile (entraînement / Prefect), mlflow.Dockerfile
deploy/                  docker-compose.server.yml (staging + prod + plateforme), Caddyfile, deploy.sh, rollback.sh
.github/workflows/       ci.yml, cd.yml, ct.yml
notebooks/               01_eda.ipynb, train_colab.ipynb
scripts/                 données (Kaggle, synthétiques), simulations (dérive, nouvelles données), smoke tests
```
