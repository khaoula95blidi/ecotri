"""Génère de petits jeux de données SYNTHÉTIQUES pour tester tout le pipeline sans télécharger les vrais.

- classification : data/raw/garbage_classification/<classe>/*.png (formes colorées + bruit)
- détection      : data/raw/taco/annotations.json (format COCO/TACO) + batch_1/*.jpg

Utilisé par le test de fumée du pipeline (scripts/smoke_pipeline.sh, job CI `pipeline-smoke`).
Ne JAMAIS l'exécuter dans un clone contenant les vraies données : il écrit dans data/raw/.

Usage : python scripts/make_synthetic_data.py --root /tmp/ecotri-smoke --n 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = {"battery": (200, 30, 30), "paper": (240, 240, 230), "plastic": (230, 200, 40)}
DET_CATS = [
    {"id": 1, "name": "Drink can", "supercategory": "Can"},
    {"id": 2, "name": "Clear plastic bottle", "supercategory": "Bottle"},
    {"id": 3, "name": "Glass bottle", "supercategory": "Bottle"},
]
DET_COLORS = {1: (150, 150, 160), 2: (60, 160, 230), 3: (30, 120, 40)}


def classification(root: Path, n: int, rng: np.random.Generator) -> None:
    for i, (label, color) in enumerate(CLASSES.items()):
        d = root / "data" / "raw" / "garbage_classification" / label
        d.mkdir(parents=True, exist_ok=True)
        for k in range(n):
            bg = rng.integers(0, 90, 3)
            arr = np.clip(rng.normal(bg, 25, (128, 128, 3)), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
            draw = ImageDraw.Draw(img)
            x0, y0 = rng.integers(10, 50, 2)
            shape = [x0, y0, x0 + rng.integers(40, 70), y0 + rng.integers(40, 70)]
            c = tuple(int(v) for v in np.clip(np.array(color) + rng.integers(-20, 20, 3), 0, 255))
            (draw.ellipse if i % 2 else draw.rectangle)(shape, fill=c)
            img.save(d / f"{label}_{k:03d}.png")


def detection(root: Path, n: int, rng: np.random.Generator) -> None:
    raw = root / "data" / "raw" / "taco"
    (raw / "batch_1").mkdir(parents=True, exist_ok=True)
    images, anns, aid = [], [], 0
    for k in range(n):
        w, h = 320, 240
        img = Image.fromarray(rng.integers(90, 140, (h, w, 3), dtype=np.uint8))
        draw = ImageDraw.Draw(img)
        for _ in range(rng.integers(1, 4)):
            cat = int(rng.integers(1, 4))
            bw, bh = int(rng.integers(40, 90)), int(rng.integers(40, 90))
            x, y = int(rng.integers(0, w - bw)), int(rng.integers(0, h - bh))
            draw.rectangle([x, y, x + bw, y + bh], fill=DET_COLORS[cat])
            aid += 1
            box = [x, y, bw, bh]
            anns.append({"id": aid, "image_id": k, "category_id": cat, "bbox": box, "area": bw * bh, "iscrowd": 0})
        name = f"batch_1/{k:04d}.jpg"
        img.save(raw / name, quality=92)
        images.append({"id": k, "file_name": name, "width": w, "height": h})
    coco = {"images": images, "annotations": anns, "categories": DET_CATS}
    (raw / "annotations.json").write_text(json.dumps(coco))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--n", type=int, default=30, help="images par classe / images de détection x2")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    root = Path(args.root)
    classification(root, args.n, rng)
    detection(root, args.n * 2, rng)
    print(f"Données synthétiques écrites dans {root / 'data' / 'raw'}")


if __name__ == "__main__":
    main()
