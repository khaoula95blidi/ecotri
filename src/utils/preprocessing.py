"""Prétraitement NumPy (sans torch) — identique au transform d'évaluation torchvision :
Resize(côté court = size*256/224) -> CenterCrop(size) -> [0,1] -> Normalize ImageNet.
Utilisé par le backend (ONNX Runtime) et pour l'affichage Grad-CAM.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.utils.common import IMAGENET_MEAN, IMAGENET_STD


def resize_center_crop(img: Image.Image, size: int, resize_ratio: float = 256 / 224) -> Image.Image:
    img = img.convert("RGB")
    short = int(size * resize_ratio)
    w, h = img.size
    scale = short / min(w, h)
    nw, nh = max(short, round(w * scale)), max(short, round(h * scale))
    img = img.resize((nw, nh), Image.BILINEAR)
    left, top = (nw - size) // 2, (nh - size) // 2
    return img.crop((left, top, left + size, top + size))


def image_to_input(img: Image.Image, size: int) -> np.ndarray:
    """PIL -> tenseur (1, 3, size, size) float32 normalisé."""
    arr = np.asarray(resize_center_crop(img, size), dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def jet_colormap(v: np.ndarray) -> np.ndarray:
    """v in [0,1] (H,W) -> RGB uint8 (H,W,3)."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def overlay_heatmap(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Superpose une carte (h,w) normalisée [0,1] sur l'image (redimensionnée à la taille de l'image)."""
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    heat = jet_colormap(np.asarray(cam_img, np.float32) / 255.0)
    base = np.asarray(img.convert("RGB"), np.float32)
    out = (1 - alpha) * base + alpha * heat
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def upsample_cam(cam: np.ndarray, size: int) -> np.ndarray:
    """Agrandit une carte (h,w) [0,1] en (size,size) par interpolation bilinéaire."""
    img = Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return np.asarray(img, np.float32) / 255.0


def cam_to_bbox(cam: np.ndarray, threshold: float = 0.5) -> list[float] | None:
    """Localisation faiblement supervisée : boîte englobant la zone où CAM >= seuil.

    Retourne [x0, y0, x1, y1] normalisés dans [0,1] (repère du crop carré du modèle),
    ou None si la carte est vide.
    """
    up = upsample_cam(cam, 224)
    ys, xs = np.where(up >= threshold)
    if len(xs) == 0:
        return None
    n = up.shape[0]
    return [round(xs.min() / n, 4), round(ys.min() / n, 4), round((xs.max() + 1) / n, 4), round((ys.max() + 1) / n, 4)]


def draw_bbox(
    img: Image.Image, bbox: list[float], text: str, color: tuple[int, int, int] = (34, 163, 90)
) -> Image.Image:
    """Dessine la boîte (coordonnées normalisées) et son label sur une copie de l'image."""
    from PIL import ImageDraw

    out = img.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    x0, y0, x1, y1 = bbox[0] * w, bbox[1] * h, bbox[2] * w, bbox[3] * h
    lw = max(2, w // 150)
    d.rectangle([x0, y0, x1, y1], outline=color, width=lw)
    tw = d.textlength(text)
    ty = y0 - 14 if y0 >= 14 else y0
    d.rectangle([x0, ty, x0 + tw + 8, ty + 14], fill=color)
    d.text((x0 + 4, ty + 1), text, fill=(255, 255, 255))
    return out
