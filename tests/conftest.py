"""Configuration commune des tests : environnement isolé (aucun modèle réel, logs dans un dossier temporaire)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="ecotri-tests-"))
os.environ.setdefault("ECOTRI_ENV", "test")
os.environ.setdefault("ECOTRI_MODEL_SOURCE", "local")
os.environ.setdefault("ECOTRI_MODEL_DIR", str(_TMP / "models"))
os.environ.setdefault("ECOTRI_PREDICTION_LOG", str(_TMP / "logs" / "predictions.jsonl"))
os.environ.setdefault("ECOTRI_ADMIN_TOKEN", "test-token")
os.environ.setdefault("ECOTRI_LOG_JSON", "false")
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{_TMP / 'mlflow.db'}")
