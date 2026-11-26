# Documentation de l'API

Documentation interactive **Swagger / OpenAPI** générée par FastAPI :
- local : http://localhost:8000/docs (ReDoc : `/redoc`, schéma : `/openapi.json`)
- serveur : `https://<DOMAIN>/api/docs` et `https://staging.<DOMAIN>/api/docs`

Toutes les réponses sont validées par des schémas Pydantic stricts (`extra="forbid"`) et portent les en-têtes
`X-Process-Time-Ms` (durée serveur) et `X-Request-ID` (corrélation avec les logs JSON et le journal des prédictions ;
fourni par le client ou généré).

## Endpoints

| Méthode | Endpoint | Tag | Description |
|---|---|---|---|
| GET | `/health` | Monitoring | État, environnement, source des modèles, versions classifieur/détecteur, GPU, uptime |
| GET | `/model/metadata` | Modèle | Architecture, classes, bacs, métriques de test, quantification |
| GET | `/model/benchmark` | Modèle | Benchmark des 4 architectures (404 si absent) |
| POST | `/predict` | Inférence | Image → classe, confiance, bac, top-5, latence (ONNX Runtime INT8) |
| POST | `/predict/visualize` | Inférence | Image → PNG annoté (Grad-CAM + boîte) |
| POST | `/predict/explain` | Inférence | Image → carte Grad-CAM 28×28 + boîte normalisée (rendu canvas) |
| POST | `/detect?conf=0.25` | Détection | Image → **toutes** les boîtes YOLO (classe, confiance, bac, pixels + normalisé), résumé par bac |
| POST | `/admin/reload` | Admin | Recharge les modèles (nouvel alias du registre) — en-tête `X-Admin-Token` requis |
| GET | `/monitoring/stats` | Monitoring | Fenêtre glissante : latences p50/p95, confiance, distribution des classes, dérive |
| GET | `/monitoring/drift` | Monitoring | Tests KS par descripteur + confiance, TVD des classes prédites |
| GET | `/metrics` | Monitoring | Métriques Prometheus |

## Exemples

```bash
curl -s -F "file=@bouteille.jpg" http://localhost:8000/predict | jq
```
```json
{
  "filename": "bouteille.jpg",
  "predicted_class": "plastic",
  "confidence": 0.973,
  "bin": "Bac jaune (emballages)",
  "top_k": [{"label": "plastic", "probability": 0.973, "bin": "Bac jaune (emballages)"}, "..."],
  "inference_time_ms": 18.4,
  "model_version": "7"
}
```

```bash
curl -s -F "file=@plage.jpg" "http://localhost:8000/detect?conf=0.3" | jq
```
```json
{
  "filename": "plage.jpg",
  "image_width": 1280, "image_height": 960, "count": 2,
  "detections": [
    {"label": "plastic", "confidence": 0.81, "bin": "Bac jaune (emballages)",
     "box": [412.0, 300.5, 640.2, 720.0], "box_normalized": [0.3219, 0.313, 0.5002, 0.75]},
    {"label": "metal", "confidence": 0.64, "bin": "Bac jaune (emballages)",
     "box": [801.3, 512.0, 902.7, 640.1], "box_normalized": [0.626, 0.5333, 0.7052, 0.6668]}
  ],
  "bins_summary": {"Bac jaune (emballages)": 2},
  "inference_time_ms": 61.2,
  "model_version": "3"
}
```

```bash
curl -s -X POST -H "X-Admin-Token: $ECOTRI_ADMIN_TOKEN" http://localhost:8000/admin/reload
# {"classifier_version":"8","detector_version":"3","model_source":"mlflow","alias":"production"}
```

## Codes d'erreur

| Code | Cas |
|---|---|
| 400 | fichier non image (type MIME) ou image corrompue |
| 401 | `/admin/reload` sans jeton valide |
| 404 | benchmark absent |
| 413 | image > `ECOTRI_MAX_UPLOAD_MB` (10 Mo) |
| 422 | payload invalide (fichier manquant, `conf` hors [0.01, 0.99]) |
| 500 | erreur d'inférence (journalisée avec `request_id`) |
| 503 | modèle (ou détecteur) non chargé |

## Configuration (variables `ECOTRI_*`)

| Variable | Défaut | Rôle |
|---|---|---|
| `ECOTRI_ENV` | `dev` | `dev` / `staging` / `prod` (exposé dans `/health`, labels, logs) |
| `ECOTRI_MODEL_SOURCE` | `local` | `local` (dossier `models/`) ou `mlflow` (Model Registry) |
| `ECOTRI_MODEL_ALIAS` | `production` | alias chargé quand la source est `mlflow` |
| `ECOTRI_MLFLOW_TRACKING_URI` | — | serveur MLflow |
| `ECOTRI_ONNX_FILE` | `auto` | `auto` = fichier validé par l'évaluation (`metadata.serving_file` : INT8 seulement si la chute de F1 ≤ 0,02, sinon FP32) |
| `ECOTRI_ENABLE_DETECTION` | `true` | charge le détecteur YOLO |
| `ECOTRI_DETECTION_CONF` / `_IOU` | metadata | seuils de détection |
| `ECOTRI_PREDICTION_LOG` | `logs/predictions.jsonl` | journal structuré des prédictions (Evidently) |
| `ECOTRI_ADMIN_TOKEN` | — | protège `/admin/reload` |
| `ECOTRI_ROOT_PATH` | `""` | `/api` derrière Nginx (Swagger) |
| `ECOTRI_DRIFT_WINDOW` / `_ALPHA` | 200 / 0.01 | fenêtre et seuil des tests KS en ligne |

## Tests de l'API
- `tests/integration/` : endpoints, payloads (400/413/422/503), latence p95 de `/predict`, détection (ONNX réel),
  rechargement admin, chargement depuis le Model Registry, logs JSONL, métriques Prometheus.
- `scripts/smoke_api.py` : mêmes vérifications contre une API déployée (utilisé par le CD sur staging et prod).
