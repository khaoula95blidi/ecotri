"""Wrapper du modèle : ONNX Runtime pour /predict, PyTorch (lazy) pour Grad-CAM."""

from __future__ import annotations

import io
import logging
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from src.utils.common import BIN_MAPPING, load_json
from src.utils.preprocessing import image_to_input, softmax

logger = logging.getLogger("ecotri.inference")


class InvalidImageError(ValueError):
    pass


def read_image(data: bytes) -> Image.Image:
    """Décode et valide une image ; lève InvalidImageError si le contenu n'est pas une image."""
    if not data:
        raise InvalidImageError("Fichier vide.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise InvalidImageError("Le fichier n'est pas une image valide.") from e
    return img.convert("RGB")


class ModelService:
    def __init__(self, model_dir: Path, onnx_file: str, checkpoint_file: str = "best.pt", enable_gradcam: bool = True):
        self.model_dir = Path(model_dir)
        self.metadata = load_json(self.model_dir / "metadata.json")
        if onnx_file == "auto":  # fichier choisi par l'évaluation (INT8 seulement s'il ne dégrade pas le F1)
            onnx_file = self.metadata.get("serving_file", "model_int8.onnx")
        path = self.model_dir / onnx_file
        if not path.exists():
            path = self.model_dir / "model.onnx"
        self.model_file = path.name
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.classes: list[str] = self.metadata["classes"]
        self.img_size: int = self.metadata["img_size"]
        self.version: str = self.metadata.get("version", "unknown")
        self._ckpt_path = self.model_dir / checkpoint_file
        self._gradcam_enabled = enable_gradcam
        self._torch_model = None
        self._lock = threading.Lock()
        logger.info("Modèle chargé : %s (%s)", path.name, self.session.get_providers())

    # ------------------------------------------------------------------ infos
    @property
    def gpu_available(self) -> bool:
        return "CUDAExecutionProvider" in self.session.get_providers()

    @property
    def gradcam_available(self) -> bool:
        if not (self._gradcam_enabled and self._ckpt_path.exists()):
            return False
        try:
            import torch  # noqa: F401
            import timm  # noqa: F401
        except ImportError:
            return False
        return True

    def _bin(self, label: str) -> str:
        return self.metadata.get("bins", {}).get(label) or BIN_MAPPING.get(label, "Inconnu")

    # -------------------------------------------------------------- inférence
    def predict(self, img: Image.Image, top_k: int = 5) -> dict:
        x = image_to_input(img, self.img_size)
        t0 = time.perf_counter()
        logits = self.session.run(None, {self.input_name: x})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        probs = softmax(logits)
        order = np.argsort(probs)[::-1][:top_k]
        top = [
            {"label": self.classes[i], "probability": float(probs[i]), "bin": self._bin(self.classes[i])} for i in order
        ]
        return {
            "predicted_class": top[0]["label"],
            "confidence": top[0]["probability"],
            "bin": top[0]["bin"],
            "top_k": top,
            "inference_time_ms": round(ms, 2),
            "model_version": self.version,
        }

    def _load_torch(self):
        with self._lock:
            if self._torch_model is None:
                import torch

                from src.models.architecture import build_model

                ckpt = torch.load(self._ckpt_path, map_location="cpu", weights_only=False)
                model = build_model(ckpt["model_name"], len(ckpt["classes"]), pretrained=False)
                model.load_state_dict(ckpt["state_dict"])
                self._torch_model = model.eval()
        return self._torch_model

    def _gradcam(self, img: Image.Image):
        if not self.gradcam_available:
            raise RuntimeError("Grad-CAM indisponible (checkpoint .pt ou PyTorch manquant).")
        from src.utils.gradcam import gradcam_image

        model = self._load_torch()
        t0 = time.perf_counter()
        overlay, target, probs, cam, bbox = gradcam_image(model, img, self.img_size, label_fn=lambda i: self.classes[i])
        ms = (time.perf_counter() - t0) * 1000
        label = self.classes[target]
        info = {
            "label": label,
            "confidence": float(probs[target]),
            "bin": self._bin(label),
            "ms": round(ms, 2),
        }
        return overlay, cam, bbox, info

    def visualize(self, img: Image.Image) -> tuple[bytes, dict]:
        """PNG annoté : heatmap Grad-CAM + boîte englobante + label."""
        overlay, _, _, info = self._gradcam(img)
        buf = io.BytesIO()
        overlay.save(buf, format="PNG")
        return buf.getvalue(), info

    def explain(self, img: Image.Image, grid: int = 28) -> dict:
        """Données brutes pour le rendu canvas côté client : carte CAM + bbox normalisée."""
        from src.utils.preprocessing import upsample_cam

        _, cam, bbox, info = self._gradcam(img)
        return {
            "predicted_class": info["label"],
            "confidence": info["confidence"],
            "bin": info["bin"],
            "bbox": bbox,
            "cam": np.round(upsample_cam(cam, grid), 3).tolist(),
            "crop_fraction": round(224 / 256, 4),
            "inference_time_ms": info["ms"],
        }
