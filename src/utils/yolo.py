"""Pré/post-traitement YOLO (v8 / 11) en NumPy pur — utilisé par l'API (ONNX Runtime) sans PyTorch.

Sortie ONNX Ultralytics (détection) : (1, 4 + nc, N) avec pour chaque ancre
[cx, cy, w, h] (pixels de l'image letterboxée) puis nc scores de classe (sigmoïde déjà appliquée).
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def letterbox(img: Image.Image, size: int = 640, color: int = 114) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Redimensionne en conservant le ratio et complète en carré `size` (comme Ultralytics).

    Retourne (tenseur (1,3,size,size) float32 [0,1], ratio, (pad_x, pad_y)).
    """
    img = img.convert("RGB")
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (color, color, color))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (px, py))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)[None], r, (px, py)


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU d'une boîte [x0,y0,x1,y1] avec un tableau (M,4)."""
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Non-Maximum Suppression glouton ; retourne les indices conservés (scores décroissants)."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = box_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious < iou_thr]
    return keep


def decode(
    output: np.ndarray,
    ratio: float,
    pad: tuple[int, int],
    orig_size: tuple[int, int],
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
    max_det: int = 100,
) -> list[dict]:
    """(1, 4+nc, N) -> liste de détections dans le repère de l'image d'origine (NMS par classe)."""
    pred = output[0].T  # (N, 4+nc)
    scores_all = pred[:, 4:]
    cls = scores_all.argmax(1)
    conf = scores_all[np.arange(len(cls)), cls]
    mask = conf >= conf_thr
    if not mask.any():
        return []
    pred, cls, conf = pred[mask], cls[mask], conf[mask]
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= ratio
    W, H = orig_size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
    out = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        for k in nms(boxes[idx], conf[idx], iou_thr):
            j = idx[k]
            out.append({"class_id": int(c), "confidence": float(conf[j]), "box": boxes[j].tolist()})
    out.sort(key=lambda d: -d["confidence"])
    return out[:max_det]
