# Monitoring, dérive et maintenance des modèles

Le rapport chiffré (performances hors-ligne, état de la production, dérive Evidently) est **généré** :
```bash
python -m src.monitoring.drift_report                       # reports/monitoring/drift_report.html + drift_summary.json
python -m src.monitoring.report --api http://localhost:8000 --prometheus http://localhost:9090
# -> reports/monitoring/monitoring_report.md
```
Le flow Prefect `drift-monitoring/hourly` régénère ces deux fichiers toutes les heures.

## 1. Logging structuré

| Flux | Format | Contenu |
|---|---|---|
| Logs applicatifs (stdout) | JSON par ligne | `ts`, `level`, `logger`, `msg`, `request_id`, `endpoint`, `status`, `duration_ms`, `env` |
| Journal des prédictions | JSONL (`logs/<env>/predictions.jsonl`, rotation 50 Mo × 5) | `event` (`prediction` / `error`), `request_id`, `endpoint`, `model_version`, classe, confiance, top-3 ou détections, latence, **descripteurs d'image** |

Le journal est la matière première de la détection de dérive hors-ligne et permet d'auditer chaque réponse (corrélation par `X-Request-ID`).

## 2. Métriques de performance en production (Prometheus)

| Métrique | Type | Sens |
|---|---|---|
| `ecotri_http_requests_total{method,endpoint,status,env}` | counter | débit, taux d'erreur |
| `ecotri_http_request_duration_seconds` | histogram | latence HTTP |
| `ecotri_inference_duration_seconds` / `ecotri_detection_duration_seconds` | histogram | latence des modèles |
| `ecotri_predictions_total{predicted_class}` / `ecotri_detections_total{label}` | counter | distribution des sorties |
| `ecotri_prediction_confidence` / `ecotri_low_confidence_total` | histogram / counter | confiance (proxy de performance sans vérité terrain) |
| `ecotri_detection_objects_per_image` | histogram | densité d'objets |
| `ecotri_drift_ks_statistic`, `ecotri_drift_p_value`, `ecotri_drift_detected{feature}` | gauge | dérive en ligne (KS, Bonferroni) |
| `ecotri_prediction_drift_tvd` | gauge | dérive de la distribution des classes prédites |
| `ecotri_model_reloads_total{status}`, `ecotri_model_info` | counter / info | traçabilité des versions servies |

Grafana (dashboard provisionné, variable `env` = dev/staging/prod) : service, prédictions, dérive, détection YOLO, rechargements.

## 3. Détection de dérive — deux niveaux

| Niveau | Outil | Référence | Fenêtre | Décision |
|---|---|---|---|---|
| En ligne (temps réel) | Tests KS dans l'API (`backend/app/drift.py`) sur luminosité, contraste, saturation, netteté, ratio + confiance ; TVD des classes | échantillon du train (`reference_stats.json`, bundle du modèle) | 200 dernières requêtes | alertes Prometheus |
| Hors-ligne (lot) | **Evidently** `DataDriftPreset` sur le journal JSONL | même référence | 500 dernières prédictions | part de colonnes en dérive ≥ `monitoring.drift_share_threshold` (0,4) → CT |

## 4. Alertes (Prometheus → Alertmanager)

| Alerte | Condition | Routage |
|---|---|---|
| `BackendDown` | cible injoignable 30 s | notifications |
| `HighErrorRate` | > 5 % de 5xx sur 5 min | notifications (envisager un rollback) |
| `HighInferenceLatencyP95` / `HighDetectionLatencyP95` | p95 > 200 ms / 500 ms | notifications |
| `InputDataDrift` / `ConfidenceDrift` | KS significatif | **webhook CT** + notifications |
| `PredictionDistributionShift` | TVD > 0,3 | **webhook CT** + notifications |
| `HighLowConfidenceRate` | > 30 % de confiance < 0,5 | notifications |

Le webhook CT (`src/pipelines/webhook.py`) lance `continuous-training/ct-on-demand` (délai de garde de 6 h) et, si configuré, le workflow GitHub `ct.yml`.

## 5. Procédure de réentraînement et de mise à jour

1. **Déclencheurs** : nouvelles données (`data/incoming/`, flow quotidien), dérive (Evidently horaire ou alerte), planification hebdomadaire, push de `data/*.dvc` / `params.yaml` (GitHub `ct.yml`), lancement manuel (UI Prefect).
2. **Ingestion** : validation (format, taille, classe connue), dédoublonnage MD5, copie dans `data/raw`, `dvc add` + `dvc push`, commit du `.dvc` (si `ECOTRI_GIT_COMMIT=1`).
3. **Réentraînement** : `dvc repro` (seules les étapes impactées sont recalculées), tracking MLflow.
4. **Quality gate** (`params.yaml > quality_gate`) : seuil absolu (F1-macro ≥ 0,85 / mAP50 ≥ 0,30), pas de régression vs `@production` au-delà de la tolérance, budget de latence.
5. **Promotion** : `@staging` → reload + smoke test staging → `@production` → reload + smoke test prod.
6. **Rollback** : `python -m src.models.registry rollback --model classifier` + `POST /admin/reload` (ou `deploy/rollback.sh model classifier`).
7. **Traçabilité** : chaque version du registre est liée à son run MLflow (paramètres, métriques, artefacts), au commit Git et au `dvc.lock` (hash exact des données).

## 6. Démonstration
```bash
python scripts/simulate_drift.py                    # 60 images normales puis 60 assombries/floues
python -m src.pipelines.flows monitoring --api http://localhost:8000
python scripts/simulate_new_data.py --per-class 5   # lot de nouvelles images
python -m src.pipelines.flows ct                    # ingestion -> dvc repro -> gate -> promotion
```
