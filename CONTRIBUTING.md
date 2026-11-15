# Organisation de l'équipe (4 étudiantes)

## Rôles

Chacune reste responsable de l'ensemble du projet : la soutenance comporte des questions individuelles sur tout le code. Les rôles servent à fixer qui **mène** chaque partie.

| Membre | Rôle | Responsabilités principales | Fichiers « propriétaire » |
|---|---|---|---|
| **M1** | Lead Deep Learning / Research | Données, entraînement, **benchmark des 4 architectures**, ablations (loss, MixUp/CutMix), IC bootstrap, McNemar, analyse d'erreurs, Grad-CAM, quantification INT8/FP16 | `src/data/`, `src/models/`, `src/utils/gradcam.py`, `params.yaml`, `notebooks/` |
| **M2** | Lead MLOps | DVC (remote DagsHub, pipeline `dvc.yaml` + `foreach`), MLflow (tracking, Registry staging/production), CI GitHub Actions, reproductibilité | `dvc.yaml`, `.github/workflows/ci-tests.yml`, `docker-build.yml`, `requirements*.txt` |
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
| **J1** fin S2 : démarrage | Analyse du dataset, `prepare` (doublons, split) | Repo GitHub, protection des branches, DVC + DagsHub, `dvc add` des données | Squelette FastAPI + `/health` | Squelette React + Tailwind, dropzone |
| **J2** fin S4 : modélisation | Baseline MobileNetV3, puis ConvNeXt-T + Focal + MixUp | MLflow Registry, `dvc repro`, CI pytest/lint | `/predict` ONNX, tests, Dockerfile backend | Galerie, webcam, barres de probabilités |
| **J3** fin S6 : API + conteneurs | **Benchmark des 4 architectures** + ablations, INT8 statique | Pipeline `train_bench` + `benchmark`, build Docker en CI | Grad-CAM (`/visualize`, `/explain`), **Prometheus + dérive**, Grafana | Canvas Grad-CAM + boîte, latences |
| **J4** soutenance | Analyse d'erreurs, rapport | Workflow CD, captures MLflow/DVC | **Déploiement cloud**, alertes, démo de dérive | Vues Benchmark et Monitoring, finitions UX |

## Démo de soutenance (15–20 min, sans slides)

1. **M4** : `docker-compose up --build`, puis upload, galerie, webcam en direct, Grad-CAM + boîte, latences. Ensuite l'URL cloud HTTPS.
2. **M1** : vue Benchmark (IC, McNemar, Pareto), justification du choix du modèle et de l'INT8 statique.
3. **M2** : MLflow (runs, Registry), `dvc dag`, `dvc exp show`, workflows GitHub Actions au vert.
4. **M3** : `simulate_drift.py` en direct, puis Grafana qui passe au rouge et l'alerte Prometheus qui se déclenche, puis le workflow CD.
5. Questions sur le code : chacune doit pouvoir expliquer le pipeline de bout en bout.
