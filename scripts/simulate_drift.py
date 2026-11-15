"""Simulation de dérive pour la démo de monitoring (Grafana / panneau Monitoring du frontend).

Phase 1 : envoie des images de TEST normales  -> pas de dérive attendue
Phase 2 : envoie les mêmes images dégradées (caméra sombre + floue) -> dérive détectée
         sur la luminosité, le contraste et la netteté (test KS), alertes Prometheus.

Usage :
    python scripts/simulate_drift.py                      # API locale http://localhost:8000
    python scripts/simulate_drift.py --api http://<vm>/api --n 80
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]


def degrade(img: Image.Image, mode: str) -> Image.Image:
    if mode == "dark":
        img = ImageEnhance.Brightness(img).enhance(0.35)
    elif mode == "blur":
        img = img.filter(ImageFilter.GaussianBlur(4))
    elif mode == "dark+blur":
        img = ImageEnhance.Brightness(img.filter(ImageFilter.GaussianBlur(4))).enhance(0.35)
    elif mode == "washed":
        img = ImageEnhance.Color(ImageEnhance.Contrast(img).enhance(0.4)).enhance(0.2)
    return img


def send(client: httpx.Client, api: str, img: Image.Image, name: str) -> dict:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    r = client.post(f"{api}/predict", files={"file": (name, buf.getvalue(), "image/jpeg")})
    r.raise_for_status()
    return r.json()


def show_drift(client: httpx.Client, api: str, title: str) -> None:
    d = client.get(f"{api}/monitoring/drift").json()
    print(f"\n=== {title} | fenêtre={d['window_size']} | dérive={'OUI' if d['drift_detected'] else 'non'} ===")
    for name, t in {**d["features"], "confidence": d["confidence"] or {}}.items():
        if t and t.get("ks_statistic") is not None:
            flag = "DÉRIVE" if t["drift"] else "ok"
            print(
                f"  {name:<13} KS={t['ks_statistic']:.3f}  p={t['p_value']:.2e}  "
                f"moy={t['current_mean']:.3f} (réf {t['reference_mean']:.3f})  {flag}"
            )
    if d.get("prediction_tvd") is not None:
        print(f"  TVD classes prédites vs train = {d['prediction_tvd']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=60, help="images par phase (>= fenêtre min. de 30)")
    ap.add_argument("--mode", default="dark+blur", choices=["dark", "blur", "dark+blur", "washed"])
    ap.add_argument("--delay", type=float, default=0.0)
    args = ap.parse_args()

    test_csv = ROOT / "data" / "processed" / "test.csv"
    if not test_csv.exists():
        sys.exit("data/processed/test.csv introuvable (dvc pull / dvc repro prepare).")
    paths = pd.read_csv(test_csv)["path"].sample(frac=1, random_state=0).tolist()
    paths = (paths * (args.n // max(len(paths), 1) + 1))[: args.n]

    with httpx.Client(timeout=30) as client:
        print(f"Phase 1 : {args.n} images normales...")
        for p in paths:  # octets d'origine : pas de ré-encodage JPEG (qui lisserait le bruit -> faux positif)
            data = (ROOT / p).read_bytes()
            r = client.post(f"{args.api}/predict", files={"file": (Path(p).name, data, "image/jpeg")})
            r.raise_for_status()
            time.sleep(args.delay)
        show_drift(client, args.api, "Après images normales")

        print(f"\nPhase 2 : {args.n} images dégradées ({args.mode})...")
        for p in paths:
            send(client, args.api, degrade(Image.open(ROOT / p), args.mode), Path(p).name)
            time.sleep(args.delay)
        show_drift(client, args.api, f"Après images dégradées ({args.mode})")


if __name__ == "__main__":
    main()
