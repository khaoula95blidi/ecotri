"""Tests unitaires des FEATURES / prétraitements : descripteurs d'image, letterbox et post-traitement YOLO."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageFilter

from src.utils.image_stats import FEATURES, compute_image_stats
from src.utils.preprocessing import image_to_input, upsample_cam
from src.utils.yolo import box_iou, decode, letterbox, nms


def test_image_stats_blur_reduces_sharpness():
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    sharp, blurred = compute_image_stats(img), compute_image_stats(img.filter(ImageFilter.GaussianBlur(3)))
    assert set(sharp) == set(FEATURES)
    assert blurred["sharpness"] < sharp["sharpness"] * 0.5


def test_image_stats_grayscale_has_zero_saturation():
    s = compute_image_stats(Image.new("RGB", (50, 50), (120, 120, 120)))
    assert s["saturation"] == pytest.approx(0.0, abs=1e-6) and s["contrast"] == pytest.approx(0.0, abs=1e-6)


def test_classifier_input_is_deterministic():
    img = Image.new("RGB", (333, 222), (10, 200, 30))
    assert np.array_equal(image_to_input(img, 224), image_to_input(img, 224))


def test_upsample_cam_range():
    up = upsample_cam(np.random.rand(7, 7).astype(np.float32), 28)
    assert up.shape == (28, 28) and up.min() >= 0 and up.max() <= 1


def test_letterbox_keeps_ratio_and_pads():
    x, r, (px, py) = letterbox(Image.new("RGB", (1280, 640), "white"), 640)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32
    assert r == 0.5 and px == 0 and py == 160
    assert np.isclose(x[0, 0, 0, 0], 114 / 255)  # bande de padding grise
    assert np.isclose(x[0, 0, 320, 320], 1.0)  # image blanche


def test_iou_and_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    assert box_iou(boxes[0], boxes[1:])[0] == pytest.approx(81 / 100)
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5) == [0, 2]


def _yolo_output(rows: list[tuple], nc: int, n: int = 50) -> np.ndarray:
    """Construit une sortie (1, 4+nc, n) : rows = (cx, cy, w, h, classe, score)."""
    out = np.zeros((1, 4 + nc, n), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(rows):
        out[0, :4, i] = [cx, cy, w, h]
        out[0, 4 + c, i] = s
    return out


def test_decode_scales_back_to_original_image_and_applies_nms():
    # image 1280x640 -> ratio 0.5, pad y = 160
    out = _yolo_output(
        [
            (320, 320, 100, 100, 1, 0.9),  # objet classe 1
            (322, 321, 100, 100, 1, 0.6),  # doublon -> supprimé par NMS
            (100, 300, 40, 40, 0, 0.8),  # objet classe 0
            (500, 500, 20, 20, 2, 0.1),  # sous le seuil
        ],
        nc=3,
    )
    dets = decode(out, ratio=0.5, pad=(0, 160), orig_size=(1280, 640), conf_thr=0.25, iou_thr=0.45)
    assert [d["class_id"] for d in dets] == [1, 0]
    x0, y0, x1, y1 = dets[0]["box"]
    assert (x0, y0, x1, y1) == pytest.approx((540, 220, 740, 420))


def test_decode_empty_when_nothing_above_threshold():
    assert decode(_yolo_output([(10, 10, 5, 5, 0, 0.1)], nc=2), 1.0, (0, 0), (640, 640)) == []
