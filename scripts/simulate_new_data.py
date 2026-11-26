"""Simule l'arrivée d'un lot de nouvelles images étiquetées (démo du Continuous Training).

Copie N images de TEST par classe, légèrement transformées (recadrage, luminosité, rotation),
dans data/incoming/<classe>/ : le flow Prefect `continuous-training` (ou `python -m src.data.ingest`)
les valide, les déduplique, les ajoute au dataset, les versionne (dvc add/push) et relance l'entraînement.

Usage : python scripts/simulate_new_data.py --per-class 5
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    n = 0
    for label, g in df.groupby("label"):
        out = ROOT / "data" / "incoming" / label
        out.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(g["path"].sample(min(args.per_class, len(g)), random_state=args.seed)):
            img = Image.open(ROOT / p).convert("RGB")
            w, h = img.size
            m = rng.uniform(0.0, 0.12)
            img = img.crop((int(w * m), int(h * m), int(w * (1 - m)), int(h * (1 - m))))
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2)).rotate(rng.uniform(-10, 10))
            img.save(out / f"new_{args.seed}_{i}.jpg", quality=92)
            n += 1
    print(f"{n} nouvelles images déposées dans data/incoming/ -> lancer le flow 'continuous-training'")


if __name__ == "__main__":
    main()
