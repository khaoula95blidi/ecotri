"""Monitoring léger en mémoire : latences, distribution des classes, confiance.

La part de prédictions à faible confiance et la dérive de la distribution des classes
par rapport au train servent d'indicateurs simples de dérive (data drift) en production.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque

import numpy as np


class PredictionMonitor:
    def __init__(self, window: int = 500, low_conf_threshold: float = 0.5):
        self.window = window
        self.low_conf_threshold = low_conf_threshold
        self._records: deque[tuple[float, str, float, float]] = deque(maxlen=window)
        self._total = 0
        self._errors = 0
        self._lock = threading.Lock()

    def record(self, label: str, confidence: float, latency_ms: float) -> None:
        with self._lock:
            self._records.append((time.time(), label, confidence, latency_ms))
            self._total += 1

    def record_error(self) -> None:
        with self._lock:
            self._errors += 1

    def stats(self, reference: dict[str, float] | None = None) -> dict:
        with self._lock:
            records = list(self._records)
            total, errors = self._total, self._errors
        if not records:
            return {
                "total_predictions": total,
                "errors": errors,
                "window_size": 0,
                "latency_p50_ms": None,
                "latency_p95_ms": None,
                "mean_confidence": None,
                "low_confidence_rate": None,
                "class_distribution": {},
                "distribution_shift": None,
            }
        lat = np.array([r[3] for r in records])
        conf = np.array([r[2] for r in records])
        counts = Counter(r[1] for r in records)
        dist = {k: v / len(records) for k, v in counts.items()}
        shift = None
        if reference:
            # distance de variation totale entre distribution observée et distribution du train
            keys = set(reference) | set(dist)
            shift = round(0.5 * sum(abs(dist.get(k, 0) - reference.get(k, 0)) for k in keys), 4)
        return {
            "total_predictions": total,
            "errors": errors,
            "window_size": len(records),
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
            "mean_confidence": round(float(conf.mean()), 4),
            "low_confidence_rate": round(float((conf < self.low_conf_threshold).mean()), 4),
            "class_distribution": {k: round(v, 4) for k, v in sorted(dist.items(), key=lambda x: -x[1])},
            "distribution_shift": shift,
        }
