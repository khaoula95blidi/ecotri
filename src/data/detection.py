"""Préparation du dataset de DÉTECTION (YOLO) — étape DVC `prepare_det`.

Source par défaut : TACO (Trash Annotations in Context, ~1 500 photos, annotations COCO).
    data/raw/taco/annotations.json + data/raw/taco/batch_*/....jpg
    (Kaggle « kneroma/tacotrashdataset » ou script officiel github.com/pedropro/TACO)

Étapes :
  1. charge les annotations COCO et regroupe les 60 catégories TACO en 7 classes de tri
     (configs/detection_classes.yaml) ;
  2. corrige l'orientation EXIF (les boîtes TACO sont dans le repère de l'image affichée),
     redimensionne (côté max `max_side`) et ré-encode chaque image sans EXIF ;
  3. convertit les boîtes COCO [x, y, w, h] (pixels) en YOLO [cx, cy, w, h] normalisés ;
  4. split train / val / test par IMAGE (aucune image partagée) avec seed fixe ;
  5. écrit data/processed_detection/{images,labels}/{train,val,test}, dataset.yaml, stats.json.

Si `detection.source = yolo`, raw_dir doit déjà contenir images/ et labels/ (export Roboflow,
CVAT...) : on se contente de refaire le split et le dataset.yaml.

Usage : python -m src.data.detection
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from src.utils.common import ROOT, load_params, save_json


def load_class_map(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def map_coco_categories(categories: list[dict], cmap: dict) -> dict[int, int]:
    """id catégorie COCO -> index de classe EcoTri (catégorie prioritaire sur supercatégorie)."""
    classes = cmap["classes"]
    by_cat, by_super = cmap.get("taco_categories", {}), cmap.get("taco_supercategories", {})
    out = {}
    for c in categories:
        name = by_cat.get(c["name"]) or by_super.get(c.get("supercategory", "")) or "other"
        out[c["id"]] = classes.index(name)
    return out


def coco_to_yolo_box(box: list[float], w: int, h: int) -> tuple[float, float, float, float] | None:
    """[x, y, bw, bh] pixels -> [cx, cy, bw, bh] normalisés ; None si boîte dégénérée."""
    x, y, bw, bh = box
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def load_oriented(path: Path, ann_w: int, ann_h: int) -> Image.Image:
    """Ouvre l'image dans le repère des annotations (EXIF appliqué si nécessaire)."""
    img = Image.open(path)
    rotated = ImageOps.exif_transpose(img)
    if rotated.size == (ann_w, ann_h):
        return rotated.convert("RGB")
    return img.convert("RGB")  # annotations dans le repère brut


def split_ids(ids: list, val_size: float, test_size: float, seed: int) -> dict[str, list]:
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_test, n_val = round(n * test_size), round(n * val_size)
    return {"test": ids[:n_test], "val": ids[n_test : n_test + n_val], "train": ids[n_test + n_val :]}


def write_dataset_yaml(out: Path, classes: list[str]) -> Path:
    cfg = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: c for i, c in enumerate(classes)},
    }
    p = out / "dataset.yaml"
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return p


def prepare_taco(raw: Path, out: Path, cmap: dict, p: dict) -> dict:
    coco = json.loads((raw / "annotations.json").read_text(encoding="utf-8"))
    cat_to_cls = map_coco_categories(coco["categories"], cmap)
    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    images = {im["id"]: im for im in coco["images"] if anns.get(im["id"])}
    splits = split_ids(list(images), p["val_size"], p["test_size"], p["seed"])
    counts = {s: Counter() for s in splits}
    skipped = 0
    for split, ids in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for iid in ids:
            meta = images[iid]
            src = raw / meta["file_name"]
            if not src.exists():
                skipped += 1
                continue
            img = load_oriented(src, meta["width"], meta["height"])
            w, h = img.size
            lines = []
            for a in anns[iid]:
                box = coco_to_yolo_box(a["bbox"], w, h)
                if box is None:
                    continue
                cls = cat_to_cls[a["category_id"]]
                counts[split][cmap["classes"][cls]] += 1
                lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in box))
            if not lines:
                skipped += 1
                continue
            img.thumbnail((p["max_side"], p["max_side"]))  # coordonnées normalisées -> invariantes
            stem = Path(meta["file_name"]).with_suffix("").as_posix().replace("/", "_")
            img.save(out / "images" / split / f"{stem}.jpg", quality=92)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return {"skipped_images": skipped, "boxes_per_split": {s: dict(c) for s, c in counts.items()}}


def prepare_yolo(raw: Path, out: Path, cmap: dict, p: dict) -> dict:
    imgs = sorted(q for q in (raw / "images").rglob("*") if q.suffix.lower() in {".jpg", ".jpeg", ".png"})
    by_stem = {q.stem: q for q in imgs}
    labels = {q.stem: q for q in (raw / "labels").rglob("*.txt")}
    stems = [s for s in by_stem if s in labels]
    splits = split_ids(stems, p["val_size"], p["test_size"], p["seed"])
    counts = {s: Counter() for s in splits}
    for split, ids in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for s in ids:
            shutil.copy2(by_stem[s], out / "images" / split / by_stem[s].name)
            shutil.copy2(labels[s], out / "labels" / split / f"{s}.txt")
            for line in labels[s].read_text().split("\n"):
                if line.strip():
                    counts[split][cmap["classes"][int(line.split()[0])]] += 1
    return {"skipped_images": len(by_stem) - len(stems), "boxes_per_split": {s: dict(c) for s, c in counts.items()}}


def prepare_detection(params: dict) -> dict:
    p = params["detection"]
    raw, out = ROOT / p["raw_dir"], ROOT / p["processed_dir"]
    cmap = load_class_map(ROOT / p["class_map"])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    info = prepare_taco(raw, out, cmap, p) if p["source"] == "taco" else prepare_yolo(raw, out, cmap, p)
    write_dataset_yaml(out, cmap["classes"])
    stats = {
        "source": p["source"],
        "classes": cmap["classes"],
        "n_images": {s: len(list((out / "images" / s).glob("*"))) for s in ("train", "val", "test")},
        **info,
    }
    save_json(stats, out / "stats.json")
    save_json({"classes": cmap["classes"], "bins": cmap["bins"]}, out / "classes.json")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    stats = prepare_detection(load_params(ap.parse_args().params))
    print(f"[prepare_det] images={stats['n_images']} ignorées={stats['skipped_images']}")


if __name__ == "__main__":
    main()
