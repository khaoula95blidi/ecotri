# Démonstration live (10 minutes) — ingestion → entraînement → déploiement → prédiction → monitoring

Préparation (avant la séance) : `docker compose --profile mlops up -d --build`, données et modèles déjà poussés
(`dvc push`), un modèle `@production` pour chaque registre, onglets ouverts : application, MLflow, Prefect,
Grafana, GitHub Actions.

| Min | Étape | Ce qu'on montre | Commande / écran |
|---|---|---|---|
| 0–1 | Architecture | schéma `docs/ARCHITECTURE.md`, `dvc dag` | terminal |
| 1–3 | **Ingestion** | dépôt d'un lot d'images, flow `continuous-training` dans l'UI Prefect : validation, doublons écartés, `dvc add/push` | `make demo-new-data` puis *Run* sur `continuous-training/ct-on-demand` |
| 3–5 | **Entraînement** | `dvc repro` relance seulement les étapes impactées ; run MLflow (params, courbes, artefacts) ; comparaison des runs ; nouvelle version + quality gate | UI Prefect (logs) + UI MLflow (Experiments, Models) |
| 5–6 | **Déploiement** | alias `@staging` → `@production`, `POST /admin/reload` ; badge de version dans l'application ; workflow CD (build → GHCR → staging → prod) | UI MLflow (aliases), GitHub Actions |
| 6–8 | **Prédiction** | classification + Grad-CAM, puis **détection YOLO** multi-objets avec bacs ; Swagger | http://localhost:8080, http://localhost:8000/docs |
| 8–10 | **Monitoring** | dérive simulée → KS rouges dans Grafana → alerte `InputDataDrift` → webhook CT → nouveau flow Prefect ; rapport Evidently ; rollback en une commande | `make demo-drift`, Grafana, Alertmanager, `reports/monitoring/drift_report.html`, `make rollback` |

Captures conseillées pour les slides : UI MLflow (runs + registre), UI Prefect (déploiements + run CT),
GitHub Actions (CI/CD/CT au vert), Grafana (dérive), rapport Evidently, `dvc dag`.
