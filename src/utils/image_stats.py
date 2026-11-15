"""Statistiques d'image (NumPy pur) pour la détection de dérive des données d'entrée.

Les mêmes descripteurs sont calculés :
  - hors-ligne sur un échantillon du TRAIN  -> distribution de référence (models/reference_stats.json)
  - en ligne sur chaque image reçue par l'API -> fenêtre glissante comparée par test de Kolmogorov-Smirnov
Une caméra plus sombre, floue ou délavée en production fait ainsi "dériver" ces distributions
même quand le modèle continue de répondre avec assurance.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

FEATURES = ("brightness", "contrast", "saturation", "sharpness", "aspect_ratio")


def compute_image_stats(img: Image.Image, size: int = 224) -> dict[str, float]:
    w, h = img.size
    small = img.convert("RGB").resize((size, size), Image.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    # variance du Laplacien (4-voisins) : faible = image floue
    lap = -4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:]
    return {
        "brightness": float(lum.mean()),
        "contrast": float(lum.std()),
        "saturation": float(sat.mean()),
        "sharpness": float(lap.var() * 1000),
        "aspect_ratio": float(w / h),
    }


def ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Test de Kolmogorov-Smirnov à 2 échantillons (statistique D, p-value asymptotique)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0, 1.0
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / n
    cdf_b = np.searchsorted(b, grid, side="right") / m
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-8:
        return d, 1.0
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, float(min(1.0, max(0.0, p)))
