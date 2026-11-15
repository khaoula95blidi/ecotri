"""Détection de dérive en production (data drift + prediction drift).

- Data drift : pour chaque descripteur d'image (luminosité, contraste, saturation, netteté, ratio),
  test de Kolmogorov-Smirnov entre la fenêtre glissante des N dernières requêtes et la référence
  calculée sur le train (models/reference_stats.json). Dérive si p-value < alpha.
- Correction de Bonferroni : 6 tests simultanés (5 descripteurs + confiance) -> seuil alpha / 6
  par test, pour garder un taux global de fausses alertes <= alpha.
- Prediction drift : KS sur la confiance du modèle (référence = validation) et distance de
  variation totale (TVD) entre la distribution des classes prédites et celle du train.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from pathlib import Path

import numpy as np

from src.utils.common import load_json
from src.utils.image_stats import FEATURES, ks_2samp


class DriftDetector:
    def __init__(self, reference: dict | None, window: int = 200, min_samples: int = 30, alpha: float = 0.01):
        self.reference = reference
        self.window, self.min_samples, self.alpha = window, min_samples, alpha
        self._features: dict[str, deque] = {f: deque(maxlen=window) for f in FEATURES}
        self._confidence: deque = deque(maxlen=window)
        self._labels: deque = deque(maxlen=window)
        self._lock = threading.Lock()
        self.threshold = alpha / (len(FEATURES) + 1)  # Bonferroni

    @classmethod
    def from_file(cls, path: Path, **kw) -> "DriftDetector":
        return cls(load_json(path) if Path(path).exists() else None, **kw)

    @property
    def has_reference(self) -> bool:
        return bool(self.reference)

    def update(self, features: dict[str, float], confidence: float, label: str) -> None:
        with self._lock:
            for k in FEATURES:
                if k in features:
                    self._features[k].append(features[k])
            self._confidence.append(confidence)
            self._labels.append(label)

    def _test(self, current: list[float], ref: list[float]) -> dict:
        if len(current) < self.min_samples or not ref:
            return {
                "ks_statistic": None,
                "p_value": None,
                "drift": False,
                "current_mean": None,
                "reference_mean": round(float(np.mean(ref)), 4) if ref else None,
            }
        d, p = ks_2samp(np.array(current), np.array(ref))
        return {
            "ks_statistic": round(d, 4),
            "p_value": round(p, 6),
            "drift": bool(p < self.threshold),
            "current_mean": round(float(np.mean(current)), 4),
            "reference_mean": round(float(np.mean(ref)), 4),
        }

    def report(self) -> dict:
        with self._lock:
            feats = {k: list(v) for k, v in self._features.items()}
            conf, labels = list(self._confidence), list(self._labels)
        n = len(conf)
        if not self.reference:
            return {
                "enabled": False,
                "window_size": n,
                "min_samples": self.min_samples,
                "alpha": self.alpha,
                "features": {},
                "confidence": None,
                "prediction_tvd": None,
                "drift_detected": False,
            }
        rf = self.reference.get("features", {})
        features = {k: self._test(feats[k], rf.get(k, [])) for k in FEATURES}
        confidence = self._test(conf, self.reference.get("confidence", []))
        tvd = None
        ref_dist = self.reference.get("class_distribution") or {}
        if n >= self.min_samples and ref_dist:
            obs = {k: v / n for k, v in Counter(labels).items()}
            keys = set(ref_dist) | set(obs)
            tvd = round(0.5 * sum(abs(obs.get(k, 0) - ref_dist.get(k, 0)) for k in keys), 4)
        detected = any(f["drift"] for f in features.values()) or confidence["drift"]
        return {
            "enabled": True,
            "window_size": n,
            "min_samples": self.min_samples,
            "alpha": self.alpha,
            "features": features,
            "confidence": confidence,
            "prediction_tvd": tvd,
            "drift_detected": detected,
        }
