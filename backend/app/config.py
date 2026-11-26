from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Configuration via variables d'environnement (préfixe ECOTRI_), voir configs/environments/*.env."""

    model_config = SettingsConfigDict(env_prefix="ECOTRI_", env_file=".env", extra="ignore", protected_namespaces=())

    env: Literal["dev", "staging", "prod", "test"] = "dev"
    log_level: str = "INFO"
    log_json: bool = True

    # --- source des modèles : dossier local (dvc pull) ou MLflow Model Registry (alias) ---
    model_source: Literal["local", "mlflow"] = "local"
    model_alias: str = "production"  # alias du registre lu quand model_source=mlflow
    mlflow_tracking_uri: str | None = None
    classifier_registered_name: str = "ecotri-classifier"
    detector_registered_name: str = "ecotri-detector"
    model_cache_dir: Path = ROOT / ".model_cache"

    model_dir: Path = ROOT / "models"
    onnx_file: str = "auto"  # auto = metadata.serving_file ; sinon nom de fichier (repli sur model.onnx)
    checkpoint_file: str = "best.pt"  # utilisé uniquement pour Grad-CAM
    enable_gradcam: bool = True
    enable_detection: bool = True
    detection_subdir: str = "detection"
    detection_conf: float | None = None  # surcharge du seuil de metadata.json
    detection_iou: float | None = None

    max_upload_mb: float = 10.0
    top_k: int = 5
    drift_window: int = 200  # nb de requêtes dans la fenêtre glissante
    drift_alpha: float = 0.01  # seuil de p-value du test KS
    prediction_log: Path | None = ROOT / "logs" / "predictions.jsonl"  # logs structurés (JSONL) pour Evidently
    admin_token: str | None = None  # protège POST /admin/reload
    root_path: str = ""  # "/api" derrière le proxy Nginx (Swagger servi sur /api/docs)
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080", "http://localhost"]


settings = Settings()
