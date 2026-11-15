"""Utilitaires partagés : chargement des paramètres, seed, constantes."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Normalisation ImageNet : constantes fixes (pas calculées sur nos données
# -> aucune fuite d'information du test vers l'entraînement).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Correspondance classe -> bac de tri (affichée dans le frontend)
BIN_MAPPING = {
    "plastic": "Bac jaune (emballages)",
    "metal": "Bac jaune (emballages)",
    "cardboard": "Bac papier / carton",
    "paper": "Bac papier / carton",
    "brown-glass": "Conteneur verre",
    "green-glass": "Conteneur verre",
    "white-glass": "Conteneur verre",
    "biological": "Compost / biodéchets",
    "clothes": "Borne textile",
    "shoes": "Borne textile",
    "battery": "Point de collecte piles",
    "trash": "Ordures ménagères",
}


def load_params(path: str | Path = ROOT / "params.yaml") -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # backend sans torch
        pass


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
