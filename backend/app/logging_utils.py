"""Logging structuré : logs applicatifs JSON (stdout) + journal des prédictions (JSONL, rotation).

Le journal des prédictions est la matière première du monitoring hors-ligne : chaque ligne
contient l'horodatage, l'identifiant de requête, l'environnement, la version du modèle, la sortie
(classe, confiance ou détections), la latence et les descripteurs d'image utilisés par Evidently.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("request_id", "endpoint", "status", "duration_ms", "env"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO", json_logs: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter() if json_logs else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # remplacé par notre log de requête


class PredictionLogger:
    """Écrit une ligne JSON par prédiction / erreur (fichier tournant 50 Mo x 5)."""

    def __init__(self, path: Path | None, env: str = "dev"):
        self.env = env
        self._lock = threading.Lock()
        self._logger: logging.Logger | None = None
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.handlers.RotatingFileHandler(
                path, maxBytes=50 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
        except OSError as e:  # volume en lecture seule, etc. : l'API doit continuer de servir
            logging.getLogger("ecotri.api").warning("Journal des prédictions désactivé : %s", e)
            return
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger = logging.getLogger(f"ecotri.predictions.{id(self)}")
        self._logger.propagate = False
        self._logger.handlers[:] = [handler]
        self._logger.setLevel(logging.INFO)

    @property
    def enabled(self) -> bool:
        return self._logger is not None

    def log(self, event: str, **fields: Any) -> None:
        if not self._logger:
            return
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event,
            "env": self.env,
            **fields,
        }
        with self._lock:
            self._logger.info(json.dumps(rec, ensure_ascii=False, default=float))
