# Guide de déploiement pas à pas

Trois niveaux, du plus simple au plus complet. Chaque niveau réutilise le précédent.

| Niveau | Pour quoi | Commande principale |
|---|---|---|
| A. Poste local (dev) | développer, démontrer | `docker compose --profile mlops up -d --build` |
| B. Serveur (staging + prod) | déploiement réel HTTPS | `ENV=platform bash deploy/deploy.sh` |
| C. CI/CD/CT automatisés | push → prod, réentraînement auto | GitHub Actions (`ci.yml`, `cd.yml`, `ct.yml`) |

---

## A. Poste local

### A.1 Prérequis
Docker (+ compose v2), Python 3.11, Node 22, Git. Optionnel : un compte Kaggle (téléchargement des données).

```bash
git clone https://github.com/<user>/ecotri.git && cd ecotri
cp .env.example .env                       # identifiants de démo
make setup                                 # venv + PyTorch CPU + requirements + npm ci
source .venv/bin/activate
```

### A.2 Démarrer la plateforme MLOps
```bash
docker compose --profile mlops up -d --build
```
| Service | URL | Identifiants |
|---|---|---|
| MinIO (console) | http://localhost:9001 | `ecotri` / `ecotri-secret` |
| MLflow | http://localhost:5000 | — |
| Prefect | http://localhost:4200 | — |
| Application / API | http://localhost:8080 / http://localhost:8000/docs | — |
| Grafana / Prometheus / Alertmanager | :3000 / :9090 / :9093 | `admin` / `ecotri` |

Les buckets `dvc-store` (remote DVC) et `mlflow` (artefacts) sont créés automatiquement par `minio-init`.

### A.3 Données → DVC → MinIO
```bash
export AWS_ACCESS_KEY_ID=ecotri AWS_SECRET_ACCESS_KEY=ecotri-secret MLFLOW_TRACKING_URI=http://localhost:5000
bash scripts/download_data.sh              # Kaggle : garbage-classification + TACO, puis dvc add
git commit -m "data: datasets v1" && dvc push
```
> **Migration depuis l'ancien remote DagsHub** : `dvc remote add -f dagshub https://dagshub.com/<user>/ecotri.dvc`,
> `dvc pull -r dagshub` (avec vos identifiants DagsHub), puis `dvc push -r minio`. Le remote DagsHub peut ensuite être supprimé.

Sans aucun service (clé USB, NAS) : `dvc push -r local` (dossier `../ecotri-dvc-storage`).

### A.4 Pipeline complet (une seule commande)
```bash
dvc repro            # prepare, cross_validate, train, evaluate, benchmark, prepare_det, train_det, evaluate_det
dvc push
```
Sur CPU, l'entraînement complet est long : utilisez `notebooks/train_colab.ipynb` (GPU) ou un runner GPU. Pour **vérifier** toute la chaîne en quelques minutes sur données synthétiques : `make smoke`.

À la fin d'`evaluate` / `evaluate_det`, chaque modèle est une nouvelle version du MLflow Model Registry (`ecotri-classifier`, `ecotri-detector`) avec l'alias **`staging`** si le quality gate est passé. Promotion :
```bash
make promote MODEL=classifier && make promote MODEL=detector
```

### A.5 Orchestration Prefect
Le service `prefect-worker` sert automatiquement les déploiements (UI http://localhost:4200 → *Deployments*) :
`continuous-training/daily-new-data` (02:00), `drift-monitoring/hourly`, `continuous-training/weekly`, `continuous-training/ct-on-demand`, `training/manual`, `ingestion/manual`, `model-status/status`.

Sans docker : `python -m src.pipelines.flows training --model all` (exécution locale avec un serveur Prefect éphémère).

---

## B. Serveur (VM cloud ou machine dédiée) — staging + prod

### B.1 Préparer la VM (une fois)
VM Ubuntu 22.04/24.04, 4 vCPU / 8 Go conseillés, ports **80/443** ouverts.
```bash
curl -fsSL https://raw.githubusercontent.com/<user>/ecotri/main/deploy/setup_vm.sh | bash -s -- <user>/ecotri
nano ~/ecotri/deploy/.env       # DOMAIN, REGISTRY, secrets (voir deploy/.env.example)
```
- `DOMAIN` : sans nom de domaine, `20-61-12-34.sslip.io` (IP publique avec des tirets) ; les sous-domaines `staging.`, `mlflow.`, `prefect.`, `s3.` fonctionnent aussi.
- `BASIC_AUTH_HASH` (protège MLflow et Prefect) : `docker run --rm caddy:2.10-alpine caddy hash-password -p '<motdepasse>'` puis **doubler les `$`** dans le fichier.

### B.2 Images
Les images sont construites et poussées par le CD sur **GHCR** (`ghcr.io/<user>/ecotri-{backend,frontend,mlflow,train}`). Si le paquet est privé : `docker login ghcr.io` sur la VM avec un PAT `read:packages`.

Alternative sans GHCR (registre local) : `docker compose --profile registry up -d registry`, puis `docker tag ... localhost:5005/ecotri-backend:<tag> && docker push ...` et `REGISTRY=localhost:5005`.

### B.3 Démarrer
```bash
cd ~/ecotri
ENV=platform bash deploy/deploy.sh                 # MinIO, PostgreSQL, MLflow, Prefect, monitoring, Caddy
ENV=staging  TAG=<sha|latest> bash deploy/deploy.sh
ENV=prod     TAG=<sha|latest> bash deploy/deploy.sh
```
| URL | Contenu |
|---|---|
| `https://<DOMAIN>` | application **prod** (Grafana sous `/grafana`, Swagger sous `/api/docs`) |
| `https://staging.<DOMAIN>` | application **staging** |
| `https://mlflow.<DOMAIN>` / `https://prefect.<DOMAIN>` | UIs MLflow / Prefect (auth basique) |
| `https://s3.<DOMAIN>` | API MinIO (remote DVC pour Colab / CI) |

### B.4 Pousser données et modèles vers le serveur
Depuis votre poste (ou Colab) :
```bash
dvc remote modify --local minio endpointurl https://s3.<DOMAIN>
export AWS_ACCESS_KEY_ID=<MINIO_ROOT_USER> AWS_SECRET_ACCESS_KEY=<MINIO_ROOT_PASSWORD>
dvc push
export MLFLOW_TRACKING_URI=https://mlflow.<DOMAIN> MLFLOW_TRACKING_USERNAME=admin MLFLOW_TRACKING_PASSWORD=<motdepasse>
dvc repro evaluate evaluate_det          # enregistre les versions dans le registre du serveur
```
Les API staging/prod chargent `ecotri-classifier@staging|production` et `ecotri-detector@...` au démarrage ; après une promotion : `POST /admin/reload` (fait automatiquement par le flow `training`).

### B.5 Rollback
| Cas | Action |
|---|---|
| Nouvelle image défaillante | **automatique** : `deploy.sh` redéploie `PREV_TAG_<ENV>` si le smoke test échoue |
| Revenir à l'image précédente à la main | `ENV=prod bash deploy/rollback.sh app` (ou CD → *Run workflow* → `rollback: true`) |
| Modèle défaillant | `ENV=prod bash deploy/rollback.sh model classifier` (alias → version précédente + reload) |

---

## C. CI/CD/CT GitHub Actions

### C.1 Secrets et variables (Settings → Secrets and variables → Actions)
| Nom | Type | Usage |
|---|---|---|
| `DEPLOY_ENABLED` = `true` | variable | active les jobs de déploiement |
| `DOMAIN` | variable | URL des smoke tests post-déploiement |
| `VM_HOST`, `VM_USER`, `VM_SSH_KEY` | secrets | SSH vers la VM |
| `PREFECT_API_URL` (`https://prefect.<DOMAIN>/api`) | variable | CT délégué au serveur Prefect |
| `PREFECT_API_AUTH_STRING` (`admin:<motdepasse>`) | secret | auth basique Caddy |
| `CT_RUNNER`, `TORCH_INDEX` | variables | CT sur runner (ex. `self-hosted` GPU) si pas de Prefect |
| `DVC_S3_ENDPOINT`, `DVC_S3_ACCESS_KEY`, `DVC_S3_SECRET_KEY` | secrets | remote DVC pour le CT sur runner |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | secrets | registre pour le CT sur runner |

### C.2 Environnements GitHub
Settings → Environments : créer `staging` et `production`. Sur `production`, cocher **Required reviewers** : la mise en prod attend une approbation après les tests sur staging.

### C.3 Enchaînement
1. **CI** (`ci.yml`) à chaque push / PR : flake8 + black, tests unitaires, tests d'intégration, tests PyTorch, frontend, validation des configs (DVC, promtool, amtool, compose), build des images, **test de fumée du pipeline complet**.
2. **CD** (`cd.yml`) sur `main` / tag `v*` : CI → build + push GHCR (tag SHA) → `deploy.sh ENV=staging` → `scripts/smoke_api.py` sur staging → approbation → `deploy.sh ENV=prod` → smoke test prod.
3. **CT** (`ct.yml`) : push de `data/*.dvc` / `params.yaml`, `repository_dispatch: retrain` (envoyé par le webhook CT sur alerte de dérive), cron hebdomadaire ou manuel → flow Prefect sur le serveur, ou entraînement sur runner + PR automatique (dvc.lock + métriques + décision du gate).

### C.4 Branches
`main` protégée (PR + CI verte + 1 revue), `develop` d'intégration, `feat/*`, `fix/*`, `exp/*` (voir [CONTRIBUTING.md](../CONTRIBUTING.md)).
