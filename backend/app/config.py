from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Configuration via variables d'environnement (préfixe ECOTRI_)."""

    model_config = SettingsConfigDict(env_prefix="ECOTRI_", env_file=".env", extra="ignore")

    model_dir: Path = ROOT / "models"
    onnx_file: str = "model_int8.onnx"  # repli automatique sur model.onnx
    checkpoint_file: str = "best.pt"  # utilisé uniquement pour Grad-CAM
    enable_gradcam: bool = True
    max_upload_mb: float = 10.0
    top_k: int = 5
    drift_window: int = 200  # nb de requêtes dans la fenêtre glissante
    drift_alpha: float = 0.01  # seuil de p-value du test KS
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:8080", "http://localhost"]


settings = Settings()
