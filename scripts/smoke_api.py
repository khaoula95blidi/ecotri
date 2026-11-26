"""Tests d'intégration POST-DÉPLOIEMENT contre une API réelle (staging ou prod) — utilisés par le CD.

Vérifie : /health (modèles chargés, bon environnement), /predict et /detect (payload, schéma),
erreurs attendues (400, 422), budget de latence p95, présence des métriques Prometheus.

Usage :
    python scripts/smoke_api.py --api https://staging.<domaine>/api --env staging
    python scripts/smoke_api.py --api http://localhost:8000 --n 20 --p95-ms 800
"""

from __future__ import annotations

import argparse
import io
import sys
import time

import httpx
import numpy as np
from PIL import Image, ImageDraw


def sample_image(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(60, 200, (360, 480, 3), dtype=np.uint8))
    ImageDraw.Draw(img).rectangle([120, 90, 320, 290], fill=(30, 140, 220))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--env", help="environnement attendu (staging / prod)")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--p95-ms", type=float, default=1500.0, help="budget de latence client p95 (/predict)")
    ap.add_argument("--require-detector", action="store_true")
    args = ap.parse_args()
    api = args.api.rstrip("/")
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        print(("  OK   " if cond else "  FAIL ") + msg)
        if not cond:
            failures.append(msg)

    with httpx.Client(timeout=60) as c:
        h = c.get(f"{api}/health").json()
        print(f"health: {h}")
        check(h["model_loaded"], "classifieur chargé")
        if args.env:
            check(h.get("env") == args.env, f"environnement = {args.env}")
        if args.require_detector:
            check(h.get("detector_loaded", False), "détecteur YOLO chargé")

        img = sample_image()
        times = []
        for i in range(args.n):
            t0 = time.perf_counter()
            r = c.post(f"{api}/predict", files={"file": (f"smoke{i}.jpg", img, "image/jpeg")})
            times.append((time.perf_counter() - t0) * 1000)
            if i == 0:
                check(r.status_code == 200, f"/predict -> 200 ({r.status_code})")
                body = r.json()
                check({"predicted_class", "confidence", "bin", "top_k"} <= set(body), "/predict : schéma de réponse")
                check(0 <= body.get("confidence", -1) <= 1, "/predict : confiance dans [0,1]")
        p95 = float(np.percentile(times, 95))
        check(p95 < args.p95_ms, f"latence /predict p95 = {p95:.0f} ms < {args.p95_ms:.0f} ms")

        if h.get("detector_loaded"):
            r = c.post(f"{api}/detect", files={"file": ("scene.jpg", img, "image/jpeg")})
            check(r.status_code == 200 and "detections" in r.json(), "/detect -> 200 + détections")

        check(
            c.post(f"{api}/predict", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 400,
            "fichier non-image -> 400",
        )
        check(c.post(f"{api}/predict").status_code == 422, "payload manquant -> 422")
        check("ecotri_predictions_total" in c.get(f"{api}/metrics").text, "/metrics expose les métriques Prometheus")
        check(c.get(f"{api}/openapi.json").status_code == 200, "documentation OpenAPI disponible")

    print(f"\n{'ÉCHEC' if failures else 'SUCCÈS'} : {len(failures)} vérification(s) en échec")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
