"""Copie 1 image de TEST par classe vers frontend/public/samples/<classe>.jpg (galerie du frontend).

Usage : python scripts/make_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "public" / "samples"


def main() -> None:
    test_csv = ROOT / "data" / "processed" / "test.csv"
    if not test_csv.exists():
        sys.exit("data/processed/test.csv introuvable : lancez d'abord `dvc repro prepare`.")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(test_csv).groupby("label").head(1)
    for _, row in df.iterrows():
        img = Image.open(ROOT / row["path"]).convert("RGB")
        img.thumbnail((512, 512))
        img.save(OUT / f"{row['label']}.jpg", quality=90)
        print(f"{row['label']:>12} <- {row['path']}")


if __name__ == "__main__":
    main()
