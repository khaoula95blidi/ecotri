"""Tests de la conversion TACO (COCO) -> YOLO et du split du dataset de détection."""

from __future__ import annotations

import json

import pytest
import yaml
from PIL import Image

from src.data import detection as det
from src.utils.common import ROOT


@pytest.fixture
def cmap():
    return det.load_class_map(ROOT / "configs" / "detection_classes.yaml")


def test_class_map_covers_all_bins(cmap):
    assert set(cmap["bins"]) == set(cmap["classes"])
    assert set(cmap["taco_supercategories"].values()) <= set(cmap["classes"])


def test_category_overrides_supercategory(cmap):
    cats = [
        {"id": 1, "name": "Glass bottle", "supercategory": "Bottle"},
        {"id": 2, "name": "Clear plastic bottle", "supercategory": "Bottle"},
        {"id": 3, "name": "Mystery", "supercategory": "Nope"},
    ]
    m = det.map_coco_categories(cats, cmap)
    assert cmap["classes"][m[1]] == "glass"
    assert cmap["classes"][m[2]] == "plastic"
    assert cmap["classes"][m[3]] == "other"


def test_coco_to_yolo_box_normalizes_and_clips():
    assert det.coco_to_yolo_box([10, 20, 30, 40], 100, 200) == pytest.approx((0.25, 0.2, 0.3, 0.2))
    cx, cy, w, h = det.coco_to_yolo_box([-10, 0, 30, 10], 100, 100)  # dépasse à gauche -> rognée
    assert w == pytest.approx(0.2) and cx == pytest.approx(0.1)
    assert det.coco_to_yolo_box([5, 5, 0.2, 10], 100, 100) is None


def test_split_ids_disjoint_and_deterministic():
    s1, s2 = det.split_ids(list(range(100)), 0.15, 0.15, 7), det.split_ids(list(range(100)), 0.15, 0.15, 7)
    assert s1 == s2
    assert len(s1["test"]) == 15 and len(s1["val"]) == 15 and len(s1["train"]) == 70
    assert not (set(s1["train"]) & set(s1["test"]))


def test_prepare_taco_end_to_end(tmp_path, cmap):
    raw, out = tmp_path / "raw", tmp_path / "out"
    (raw / "batch_1").mkdir(parents=True)
    images, anns = [], []
    for i in range(10):
        Image.new("RGB", (200, 100), (i * 20, 50, 50)).save(raw / "batch_1" / f"{i}.jpg")
        images.append({"id": i, "file_name": f"batch_1/{i}.jpg", "width": 200, "height": 100})
        anns.append({"id": i, "image_id": i, "category_id": 1, "bbox": [20, 10, 50, 40]})
    cats = [{"id": 1, "name": "Drink can", "supercategory": "Can"}]
    coco = {"images": images, "annotations": anns, "categories": cats}
    (raw / "annotations.json").write_text(json.dumps(coco))
    params = {"val_size": 0.2, "test_size": 0.2, "seed": 0, "max_side": 1024}
    out.mkdir()
    info = det.prepare_taco(raw, out, cmap, params)
    det.write_dataset_yaml(out, cmap["classes"])
    n = {s: len(list((out / "images" / s).glob("*.jpg"))) for s in ("train", "val", "test")}
    assert n == {"train": 6, "val": 2, "test": 2} and info["skipped_images"] == 0
    label = next((out / "labels" / "train").glob("*.txt")).read_text().split()
    assert int(label[0]) == cmap["classes"].index("metal")
    assert [float(v) for v in label[1:]] == pytest.approx([0.225, 0.3, 0.25, 0.4])
    cfg = yaml.safe_load((out / "dataset.yaml").read_text())
    assert cfg["names"][0] == cmap["classes"][0] and cfg["train"] == "images/train"
