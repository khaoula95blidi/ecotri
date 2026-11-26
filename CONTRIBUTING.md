# Organisation de l'équipe (4 étudiantes)

## Rôles

Chacune reste responsable de l'ensemble du projet : la soutenance comporte des questions individuelles sur tout le code. Les rôles servent à fixer qui **mène** chaque partie.

| Membre | Rôle | Responsabilités principales | Fichiers « propriétaire » |
|---|---|---|---|
| **M1** | Lead Deep Learning / Research | Données, entraînement, **benchmark des 4 architectures**, ablations (loss, MixUp/CutMix), IC bootstrap, McNemar, analyse d'erreurs, Grad-CAM, quantification INT8/FP16 | `src/data/`, `src/models/`, `src/utils/gradcam.py`, `params.yaml`, `notebooks/` |
| **M2** | Lead MLOps | DVC (remote MinIO, pipeline `dvc.yaml`), MLflow auto-hébergé (tracking, Registry staging/production), Prefect (flows, CT), CI/CD/CT GitHub Actions, reproductibilité | `dvc.yaml`, `.github/workflows/ci-tests.yml`, `docker-build.yml`, `requirements*.txt` |
| **M3** | Lead Backend & Ops | FastAPI (endpoints, Pydantic, erreurs), tests pytest, **Prometheus/Grafana + détection de dérive**, **déploiement cloud** (VM, Caddy, workflow CD) | `backend/`, `monitoring/`, `deploy/`, `deploy.yml`, `scripts/simulate_drift.py` |
| **M4** | Lead Frontend & UX | React + Tailwind : dropzone, galerie, webcam (capture + flux continu), canvas Grad-CAM + boîtes, latences, vues Benchmark et Monitoring, accessibilité | `frontend/` |
| Toutes | | Rapport LaTeX (chacune rédige sa partie), README, préparation de la démo | `report/` |

## Branches et revues

- `main` : stable et déployable. Protégée : PR obligatoire, 1 approbation, CI au vert.
- `develop` : branche d'intégration. Les PR des fonctionnalités arrivent ici.
- `feat/<membre>-<sujet>`, `fix/...`, `exp/<modèle>` : une branche par tâche (par exemple `feat/m4-benchmark-view`, `exp/efficientnetv2`).
- Commits au format [Conventional Commits](https://www.conventionalcommits.org/fr) : `feat(api): ...`, `fix(front): ...`, `exp(bench): ...`, `docs: ...`.
- **Chaque PR est relue par une autre membre**, si possible d'un autre rôle (diffusion des connaissances pour la soutenance).
- Release : merge de `develop` dans `main`, puis tag `vX.Y.Z`. Le tag déclenche le déploiement cloud automatique.

```bash
git switch develop && git pull
git switch -c feat/m3-drift-alerts
# ... travail ...
# avant de pousser :
black src backend scripts && flake8 src backend scripts && pytest -q
(cd frontend && npm run lint && npm run format)
git push -u origin feat/m3-drift-alerts   # puis ouvrir une PR vers develop
```

## Planning par jalon (cahier des charges §7)

| Jalon | M1 (DL) | M2 (MLOps) | M3 (Backend/Ops) | M4 (Frontend) |
|---|---|---|---|---|
| **J1** fin S2 : démarrage | Analyse du dataset, `prepare` (doublons, split) | Repo GitHub, protection des branches, DVC + MinIO, `dvc add` des données | Squelette FastAPI + `/health` | Squelette React + Tailwind, dropzone |
| **J2** fin S4 : modélisation | Baseline MobileNetV3, puis ConvNeXt-T + Focal + MixUp | MLflow Registry, `dvc repro`, CI pytest/lint | `/predict` ONNX, tests, Dockerfile backend | Galerie, webcam, barres de probabilités |
| **J3** fin S6 : API + conteneurs | **Benchmark des 4 architectures** + ablations, INT8 statique | Pipeline `train_bench` + `benchmark`, build Docker en CI | Grad-CAM (`/visualize`, `/explain`), **Prometheus + dérive**, Grafana | Canvas Grad-CAM + boîte, latences |
| **J4** soutenance | Analyse d'erreurs, rapport | Workflow CD, captures MLflow/DVC | **Déploiement cloud**, alertes, démo de dérive | Vues Benchmark et Monitoring, finitions UX |

## Démo de soutenance

- Module **MLOps** (10 min, scénario ingestion → entraînement → déploiement → prédiction → monitoring) : voir [`docs/DEMO.md`](docs/DEMO.md).
- Module **Deep Learning avancé** : vue Benchmark (IC, McNemar, Pareto), Grad-CAM, quantification INT8, démo de dérive.

## Vérifications avant chaque PR

```bash
make lint && pytest -q          # CI locale
make smoke                      # si le pipeline (src/data, src/models, dvc.yaml) a changé
```
