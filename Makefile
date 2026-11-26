# Raccourcis EcoTri — `make help`
.PHONY: help setup data platform up down pipeline pipeline-det train-flow ct monitoring report \
        test test-unit test-integration lint format smoke demo-drift demo-new-data promote rollback

PY ?= python
export MLFLOW_TRACKING_URI ?= http://localhost:5000
export AWS_ACCESS_KEY_ID ?= ecotri
export AWS_SECRET_ACCESS_KEY ?= ecotri-secret

help:            ## Liste des commandes
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n",$$1,$$2}'

setup:           ## Environnement Python (venv) + dépendances + hooks
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -U pip && \
	pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
	cd frontend && npm ci

data:            ## Télécharge les datasets (Kaggle) et les versionne avec DVC
	bash scripts/download_data.sh && dvc push

platform:        ## Démarre la plateforme MLOps (MinIO, MLflow, Prefect, CT) + app + monitoring
	docker compose --profile mlops up -d --build

up:              ## Démarre seulement l'application + monitoring
	docker compose up -d --build

down:            ## Arrête tout
	docker compose --profile mlops --profile registry down

pipeline:        ## Rejoue tout le pipeline DVC (une seule commande) puis pousse les artefacts
	dvc pull || true
	dvc repro
	dvc push

pipeline-det:    ## Pipeline de détection YOLO uniquement
	dvc repro evaluate_det

train-flow:      ## Flow Prefect d'entraînement (dvc repro + gate + promotion)
	$(PY) -m src.pipelines.flows training --model all

ct:              ## Flow Prefect de Continuous Training (ingestion + réentraînement)
	$(PY) -m src.pipelines.flows ct

monitoring:      ## Flow Prefect de monitoring (dérive en ligne + Evidently)
	$(PY) -m src.pipelines.flows monitoring --api http://localhost:8000

report:          ## Rapport de monitoring et de performance (reports/monitoring/monitoring_report.md)
	$(PY) -m src.monitoring.drift_report && $(PY) -m src.monitoring.report --api http://localhost:8000 --prometheus http://localhost:9090

test:            ## Tous les tests (unitaires + intégration)
	pytest -v

test-unit:       ## Tests unitaires
	pytest tests/unit -v

test-integration: ## Tests d'intégration API
	pytest tests/integration -v

lint:            ## flake8 + black --check + eslint + prettier
	flake8 src backend scripts tests && black --check src backend scripts tests
	cd frontend && npm run lint && npm run format:check

format:          ## Formate le code
	black src backend scripts tests && cd frontend && npm run format

smoke:           ## Test de fumée du pipeline complet sur données synthétiques (copie isolée)
	bash scripts/smoke_pipeline.sh

demo-drift:      ## Démo : images normales puis dégradées -> dérive + alertes
	$(PY) scripts/simulate_drift.py

demo-new-data:   ## Démo : dépose un lot de nouvelles images dans data/incoming
	$(PY) scripts/simulate_new_data.py --per-class 5

promote:         ## Promeut staging -> production (MODEL=classifier|detector)
	$(PY) -m src.models.registry promote --model $(or $(MODEL),classifier) --from-alias staging --alias production
	curl -fsS -X POST -H "X-Admin-Token: $${ECOTRI_ADMIN_TOKEN:-dev-token}" http://localhost:8000/admin/reload

rollback:        ## Rollback de l'alias production (MODEL=classifier|detector)
	$(PY) -m src.models.registry rollback --model $(or $(MODEL),classifier)
	curl -fsS -X POST -H "X-Admin-Token: $${ECOTRI_ADMIN_TOKEN:-dev-token}" http://localhost:8000/admin/reload
