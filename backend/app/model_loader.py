"""Résolution des dossiers de modèles selon l'environnement.

- model_source=local  : ./models (classifieur) et ./models/detection (détecteur), via `dvc pull`.
- model_source=mlflow : bundle de service de `<nom>@<alias>` téléchargé depuis le MLflow Model
  Registry dans un cache local (staging -> alias "staging", prod -> alias "production").
  Promotion ou rollback = changement d'alias + POST /admin/reload, sans redéploiement d'image.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from backend.app.config import Settings

logger = logging.getLogger("ecotri.loader")


def _download(kind: str, name: str, s: Settings) -> Path:
    if s.mlflow_tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = s.mlflow_tracking_uri
    from src.models.registry import download_serving_bundle

    dst = s.model_cache_dir / s.model_alias / kind
    path, version = download_serving_bundle(kind, name, s.model_alias, dst)
    logger.info("Bundle %s@%s (v%s) téléchargé dans %s", name, s.model_alias, version, path)
    return path


def classifier_dir(s: Settings) -> Path:
    if s.model_source == "mlflow":
        return _download("classifier", s.classifier_registered_name, s)
    return s.model_dir


def detector_dir(s: Settings) -> Path:
    if s.model_source == "mlflow":
        return _download("detector", s.detector_registered_name, s)
    return s.model_dir / s.detection_subdir
