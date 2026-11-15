"""Grad-CAM générique pour tout CNN timm (MobileNetV3, ConvNeXt, EfficientNet, ResNet...).

Principe (Selvaraju et al., 2017) :
    A = cartes de features de la dernière couche conv  (C, H, W)
    alpha_k = moyenne spatiale de d(score_c)/dA_k
    CAM = ReLU( sum_k alpha_k * A_k )

timm sépare `forward_features` (backbone -> A) et `forward_head` (pool + classif),
ce qui évite les hooks. Nécessite PyTorch (ONNX Runtime ne calcule pas de gradients),
d'où le chargement du checkpoint .pt dans le backend pour /predict/visualize.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.utils.preprocessing import cam_to_bbox, draw_bbox, image_to_input, overlay_heatmap, resize_center_crop


def compute_gradcam(
    model: torch.nn.Module, x: torch.Tensor, target: int | None = None
) -> tuple[np.ndarray, int, np.ndarray]:
    """Retourne (cam normalisée [0,1] (h,w), classe ciblée, probabilités)."""
    model.eval()
    with torch.enable_grad():
        feats = model.forward_features(x)
        if feats.dim() != 4:
            raise ValueError("Grad-CAM nécessite des features spatiales (B,C,H,W) : modèle CNN attendu.")
        logits = model.forward_head(feats)
        probs = logits.softmax(1)[0].detach().cpu().numpy()
        target = int(logits.argmax(1).item()) if target is None else target
        grads = torch.autograd.grad(logits[0, target], feats)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1))[0].detach()
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy(), target, probs


def gradcam_image(
    model: torch.nn.Module,
    img: Image.Image,
    img_size: int,
    display_size: int = 448,
    target: int | None = None,
    label_fn=None,
) -> tuple[Image.Image, int, np.ndarray, np.ndarray, list[float] | None]:
    """Retourne (image annotée heatmap + boîte, classe, probas, cam brute, bbox normalisée)."""
    x = torch.from_numpy(image_to_input(img, img_size))
    cam, target, probs = compute_gradcam(model, x, target)
    display = resize_center_crop(img, display_size)  # même zone que le crop du modèle
    overlay = overlay_heatmap(display, cam)
    bbox = cam_to_bbox(cam)
    if bbox is not None:
        name = label_fn(target) if label_fn else str(target)
        overlay = draw_bbox(overlay, bbox, f"{name} {probs[target]:.0%}")
    return overlay, target, probs, cam, bbox
