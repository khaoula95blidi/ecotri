"""Validation des données (qualité + absence de fuite) — utilisée par `prepare`, l'ingestion et les tests.

Règles :
  - une image doit être décodable, en RGB/L/RGBA/P, d'au moins MIN_SIDE pixels de côté ;
  - les splits train / val / test ne partagent aucun chemin ni aucun hash (fuite de données) ;
  - chaque classe est présente dans chaque split (sinon F1-macro non défini).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

MIN_SIDE = 32
MAX_SIDE = 12000
ALLOWED_MODES = {"RGB", "L", "RGBA", "P", "CMYK"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ValidationReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings}


def validate_image(path: str | Path) -> str | None:
    """Retourne None si l'image est valide, sinon la raison du rejet."""
    path = Path(path)
    if path.suffix.lower() not in IMG_EXT:
        return f"extension non supportée ({path.suffix})"
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() invalide l'objet : on ré-ouvre pour lire la taille
            w, h = im.size
            mode = im.mode
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        return f"image corrompue ({type(e).__name__})"
    if min(w, h) < MIN_SIDE:
        return f"image trop petite ({w}x{h})"
    if max(w, h) > MAX_SIDE:
        return f"image trop grande ({w}x{h})"
    if mode not in ALLOWED_MODES:
        return f"mode couleur non supporté ({mode})"
    return None


def validate_splits(splits: dict[str, pd.DataFrame], classes: list[str]) -> ValidationReport:
    """Vérifie l'absence de recouvrement entre splits et la présence de toutes les classes."""
    rep = ValidationReport()
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = set(splits[a]["path"]) & set(splits[b]["path"])
            if common:
                rep.fail(f"fuite : {len(common)} image(s) communes entre {a} et {b}")
            if "md5" in splits[a] and "md5" in splits[b]:
                dup = set(splits[a]["md5"]) & set(splits[b]["md5"])
                if dup:
                    rep.fail(f"fuite : {len(dup)} hash communs entre {a} et {b}")
    for name, df in splits.items():
        missing = sorted(set(classes) - set(df["label"]))
        if missing:
            rep.fail(f"{name} : classes absentes {missing}")
        if df.empty:
            rep.fail(f"{name} : split vide")
    total = sum(len(df) for df in splits.values())
    if total and len(splits.get("test", [])) / total < 0.05:
        rep.warnings.append("test < 5 % du total : estimation des métriques peu fiable")
    return rep
