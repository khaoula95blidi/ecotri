# ♻️ EcoTri : tri intelligent des déchets par vision artificielle

Projet de module **Deep Learning Avancé**, TEK-UP 2026–2027. **Axe 1** : CNN avancé et transfer learning. Groupe de **4 étudiantes**, avec le périmètre enrichi exigé par le cahier des charges (§2).

EcoTri classe **12 catégories de déchets ménagers** et recommande le **bac de tri**. Il apporte :
- une explicabilité **Grad-CAM** avec boîte englobante ;
- un **benchmark rigoureux de 4 architectures CNN** ;
- un **déploiement cloud réel en HTTPS** ;
- un **monitoring Prometheus/Grafana avec détection de dérive des données**.

| Couche | Technologies |
|---|---|
| Modèles | PyTorch + timm : MobileNetV3-L, ResNet-50, EfficientNetV2-S, **ConvNeXt-T**. Focal Loss, MixUp/CutMix, RandAugment |
| Rigueur | IC 95 % bootstrap du F1-macro, test de **McNemar** apparié, ablations (loss, augmentations), même budget pour tous les modèles |
| Optimisation | ONNX Runtime. **INT8 statique QDQ** calibré sur la validation (÷4 en taille), FP16 |
| MLOps | **DVC** (données, poids, pipeline `foreach` du benchmark), **MLflow** (tracking + Model Registry `staging`/`production`) |
| Backend | **FastAPI** asynchrone, Pydantic strict, 4 endpoints obligatoires + `/predict/explain`, `/model/benchmark`, `/monitoring/*`, `/metrics` |
| Frontend | **React 19 + TypeScript** + Tailwind : drag & drop, galerie, webcam (capture + flux continu), canvas Grad-CAM + boîte colorée par classe, barres animées, latences, vue Benchmark et Monitoring |
| Monitoring | **Prometheus** (métriques + 6 règles d'alerte), **Grafana** (dashboard provisionné), dérive : test **KS** par descripteur d'image + confiance, **TVD** des classes prédites |
| DevOps | Dockerfiles multi-stage, `docker-compose` (5 services), GitHub Actions : CI (flake8, black, pytest + couverture, eslint, prettier, promtool), build, **CD vers une VM** (GHCR + SSH + Caddy HTTPS) |

## Démarrage rapide

```bash
git clone https://github.com/<org>/ecotri.git && cd ecotri
dvc pull                         # données + poids (models/)
docker-compose up --build
```

| Service | URL |
|---|---|
| Application | http://localhost:8080 |
| API (Swagger) | http://localhost:8000/docs |
| Grafana (admin / ecotri) | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| MLflow | DagsHub, ou `mlflow ui --backend-store-uri sqlite:///mlflow.db` |

Démo de la dérive : `python scripts/simulate_drift.py`. Le script envoie 60 images normales puis 60 images assombries et floues. Les tests KS passent au rouge et les alertes `InputDataDrift` se déclenchent dans Prometheus et Grafana.

## Dataset

[Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification), environ 15 150 images. Il est **déséquilibré** et contient des **doublons**.

```bash
unzip garbage-classification.zip -d data/raw/      # -> data/raw/garbage_classification/<classe>/*.jpg
dvc add data/raw/garbage_classification && git add data/raw/*.dvc data/raw/.gitignore
git commit -m "data: dataset v1" && dvc push
```

L'étape `prepare` retire les images corrompues, les doublons exacts (MD5) et les conflits de labels. Elle le fait **avant** le split stratifié 70/15/15. La normalisation utilise des constantes ImageNet fixes, les augmentations ne s'appliquent qu'au train et la calibration INT8 se fait sur la validation. Il n'y a donc **aucune fuite vers le test**.

## Mise en place MLOps (une fois)

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
git init && dvc init
# Remote DVC + serveur MLflow gratuits : DagsHub (connecter le repo GitHub)
dvc remote add -d origin https://dagshub.com/<org>/ecotri.dvc
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <user> && dvc remote modify origin --local password <token>
export MLFLOW_TRACKING_URI=https://dagshub.com/<org>/ecotri.mlflow MLFLOW_TRACKING_USERNAME=<user> MLFLOW_TRACKING_PASSWORD=<token>
```

## Pipeline reproductible (`dvc.yaml`)

```
prepare ─┬─> train ──────────────────────> evaluate   (modèle de production : ONNX, INT8, registre, référence de dérive)
         └─> train_bench@{4 architectures} ─> benchmark  (comparaison statistique)
```

```bash
dvc repro                                   # tout le pipeline (GPU Colab/Kaggle : notebooks/train_colab.ipynb)
dvc repro benchmark                         # seulement le benchmark des 4 architectures
dvc exp run -S train.loss=weighted_ce       # ablation via DVC experiments ; dvc exp show pour comparer
python -m src.models.evaluate --promote     # alias "production" dans le Model Registry MLflow
dvc push && git add dvc.lock && git commit -m "train: ..."
```

### Benchmark multi-architectures (`src/models/benchmark.py`)

Les 4 CNN sont entraînés avec le même split, la même seed, le même nombre d'époques, la même loss et les mêmes augmentations. Pour chacun, on mesure :
- **la précision** : accuracy, F1-macro avec **IC 95 % bootstrap** (1 000 rééchantillonnages), F1-weighted, top-2 ;
- **la significativité** : **test de McNemar** contre le meilleur modèle, sur les mêmes images ;
- **le coût** : nombre de paramètres, temps d'entraînement, taille FP32 / FP16 / INT8, latence CPU FP32 / INT8, F1 après INT8.

Le script donne aussi une **recommandation de production** : le meilleur F1 sous un budget de latence (`params.yaml > benchmark.latency_budget_ms`).

Il produit :
- `reports/benchmark/` : CSV, graphiques F1 + IC et Pareto précision/latence ;
- un run MLflow `benchmark` ;
- la vue **Modèles & MLOps** du frontend, alimentée par `/model/benchmark`.

### Quantification

La quantification **dynamique** ne touche que MatMul et Gemm, donc elle n'a quasiment aucun effet sur un CNN pur (ResNet : 44,7 → 44,7 Mo). On utilise la quantification **statique QDQ per-channel**, calibrée sur 128 images de **validation**. Mesures CPU :

| Modèle | Taille FP32 → INT8 | Latence FP32 → INT8 |
|---|---|---|
| ResNet-50 | 79 → 20 Mo | 57 → 18 ms |
| ConvNeXt-T | 111 → 28 Mo | 104 → 69 ms |

Le F1 est revérifié après quantification.

## Monitoring et dérive

| Signal | Méthode | Exposition |
|---|---|---|
| Dérive des **entrées** | Luminosité, contraste, saturation, netteté (variance du Laplacien) et ratio, calculés sur chaque image. **Test KS** entre une fenêtre glissante de 200 requêtes et la référence (échantillon du train). Correction de **Bonferroni** (α = 0,01 / 6). | `/monitoring/drift`, `ecotri_drift_*` |
| Dérive des **prédictions** | KS sur la confiance (référence : validation) + **TVD** entre la distribution des classes prédites et celle du train | `ecotri_prediction_drift_tvd` |
| Service | Débit, latence HTTP et inférence (histogrammes p50/p95), erreurs, taux de faible confiance | `/metrics` |
| Alertes | `BackendDown`, `HighInferenceLatencyP95`, `InputDataDrift`, `ConfidenceDrift`, `PredictionDistributionShift`, `HighLowConfidenceRate` | `monitoring/prometheus/alerts.yml` |

## API

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | État, modèle chargé, version, GPU, Grad-CAM disponible, uptime |
| GET | `/model/metadata` | Architecture, paramètres, classes, bacs, métriques de test, quantification |
| GET | `/model/benchmark` | Résultats du benchmark multi-architectures |
| POST | `/predict` | Image → classe, confiance, bac, top-5, latence (ONNX Runtime INT8) |
| POST | `/predict/visualize` | Image → PNG annoté (heatmap Grad-CAM + boîte + label) |
| POST | `/predict/explain` | Image → carte Grad-CAM 28×28 + boîte normalisée (rendu canvas côté client) |
| GET | `/monitoring/stats`, `/monitoring/drift` | Monitoring glissant + rapport de dérive (JSON) |
| GET | `/metrics` | Format Prometheus |

Codes d'erreur :
- `400` : le fichier n'est pas une image, ou l'image est corrompue ;
- `413` : l'image dépasse 10 Mo ;
- `404` : le benchmark est absent ;
- `503` : le modèle n'est pas chargé.

Chaque réponse porte un header `X-Process-Time-Ms`. `/predict` passe par ONNX Runtime. Grad-CAM a besoin des gradients, qu'ONNX Runtime ne calcule pas : le checkpoint PyTorch est donc chargé à la demande, en CPU-only.

**Boîtes englobantes en classification :** la boîte entoure la zone où la carte Grad-CAM dépasse 50 % de son maximum. C'est une localisation faiblement supervisée (Zhou et al., 2016). Elle est dessinée dans un `<canvas>` avec une couleur par classe.

## Déploiement cloud

Le déploiement complet est décrit dans [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). En résumé :
1. Pousser un tag `v1.0.0`.
2. GitHub Actions lance les tests, construit les images et les pousse sur GHCR.
3. Il se connecte en SSH à la VM et lance `deploy/deploy.sh` (`dvc pull` + `docker compose pull/up`).
4. Caddy fournit le HTTPS Let's Encrypt automatiquement, ce qui est nécessaire pour la webcam.
5. Un smoke test vérifie `https://<domaine>/api/health`.

## Développement local et qualité

```bash
uvicorn backend.app.main:app --reload --port 8000
cd frontend && npm install && npm run dev                  # http://localhost:5173 (proxy /api)
python scripts/make_samples.py                             # images de la galerie
pytest --cov=backend --cov=src/utils                       # 29 tests, couverture ~88 %
flake8 src backend scripts && black --check src backend scripts
cd frontend && npm run lint && npm run format:check
```

## Conformité au cahier des charges

| Exigence du cahier des charges | Où |
|---|---|
| Axe 1 : CNN avancés + transfer learning, fine-tuning sélectif | `architecture.py` (timm, ImageNet), warm-up tête gelée puis dégel (`freeze_epochs`) |
| Déséquilibre : Focal Loss, CE pondérée | `losses.py`, ablation `--loss ce / weighted_ce / focal` |
| MixUp, CutMix, RandAugment | `dataset.py`, `train.py` |
| Quantification FP16 / INT8 | `evaluate.py`, `benchmark.py` (INT8 statique QDQ, FP16) |
| Grad-CAM dans l'API et rendu dans le front | `/predict/visualize`, `/predict/explain`, `BoundingBoxCanvas.tsx` |
| Baseline vs modèle avancé, métriques adaptées | Benchmark de 4 modèles, F1 + IC, McNemar, matrice de confusion |
| **Groupe de 4 : comparaison rigoureuse de multiples architectures** | `dvc.yaml > train_bench` (foreach) + `benchmark.py` + vue Benchmark |
| **Groupe de 4 : déploiement cloud réel** | `deploy/` + `.github/workflows/deploy.yml` + `docs/DEPLOYMENT.md` |
| **Groupe de 4 : monitoring Prometheus/Grafana avec dérive des données** | `backend/app/{metrics,drift}.py`, `monitoring/`, `simulate_drift.py` |
| Swagger sur `/docs`, Pydantic strict | `schemas.py` (`extra="forbid"`) |
| `/health`, `/model/metadata`, `/predict`, `/predict/visualize` | `backend/app/main.py` |
| Codes 400 / 503 | Tests `test_api.py` |
| Tailwind, drag & drop, galerie 1 clic, webcam (capture + continu) | `Dropzone`, `Gallery`, `Webcam` |
| Barres animées, boîtes colorées par classe, latence client et serveur | `ProbabilityBars`, `BoundingBoxCanvas`, `ResultPanel` |
| DVC (données brutes + checkpoints), `.dvc` commités | `data/raw/*.dvc`, `dvc.yaml`, `dvc.lock` |
| MLflow tracking + Registry Production/Staging | `train.py`, `evaluate.py --promote` |
| ONNX + ONNX Runtime | `evaluate.py`, `inference.py` |
| Dockerfiles multi-stage + `docker-compose up --build` | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` |
| CI : flake8, black, eslint, pytest (inférence + endpoints), build | `ci-tests.yml`, `docker-build.yml` |
| Branches, revues, intégration continue | [`CONTRIBUTING.md`](CONTRIBUTING.md), template de PR |
| Rapport LaTeX, README d'installation en 1 commande | `report/rapport_technique.tex` → `rapport_technique.pdf` à la racine |

## Arborescence

```
.github/workflows/   ci-tests.yml, docker-build.yml, deploy.yml   + pull_request_template.md
src/data/            dataset.py
src/models/          architecture.py, losses.py, train.py, evaluate.py, benchmark.py
src/utils/           gradcam.py, preprocessing.py, image_stats.py, common.py
backend/app/         main.py, schemas.py, inference.py, drift.py, metrics.py, monitoring.py, config.py
backend/tests/       test_api.py, test_inference.py, test_monitoring.py
frontend/src/        App.tsx, services/api.ts, components/ (Dropzone, Gallery, Webcam, BoundingBoxCanvas,
                     ProbabilityBars, ResultPanel, MonitoringPanel, DriftTable, BenchmarkView)
monitoring/          prometheus/ (prometheus.yml, alerts.yml), grafana/ (provisioning, dashboards/ecotri.json)
deploy/              docker-compose.prod.yml, Caddyfile, setup_vm.sh, deploy.sh, .env.example
scripts/             make_samples.py, simulate_drift.py
notebooks/           train_colab.ipynb
docs/                DEPLOYMENT.md
report/              rapport_technique.tex
dvc.yaml, params.yaml, docker-compose.yml, CONTRIBUTING.md
```
#   e c o t r i  
 