"""Service de détection d'objets YOLO (ONNX Runtime, post-traitement NumPy — sans PyTorch)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import onnxruntime as ort
from PIL import Image

from src.utils.common import load_json
from src.utils.yolo import decode, letterbox

logger = logging.getLogger("ecotri.detection")


class DetectionService:
    def __init__(self, model_dir: Path, conf: float | None = None, iou: float | None = None):
        self.model_dir = Path(model_dir)
        self.metadata = load_json(self.model_dir / "metadata.json")
        path = self.model_dir / "model.onnx"
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.classes: list[str] = self.metadata["classes"]
        self.bins: dict[str, str] = self.metadata.get("bins", {})
        self.imgsz: int = int(self.metadata.get("imgsz", 640))
        self.conf = conf if conf is not None else float(self.metadata.get("conf", 0.25))
        self.iou = iou if iou is not None else float(self.metadata.get("iou", 0.45))
        self.version: str = str(self.metadata.get("version", "unknown"))
        logger.info("Détecteur chargé : %s v%s (%d classes)", path.name, self.version, len(self.classes))

    def detect(self, img: Image.Image, conf: float | None = None) -> dict:
        w, h = img.size
        x, ratio, pad = letterbox(img, self.imgsz)
        t0 = time.perf_counter()
        out = self.session.run(None, {self.input_name: x})[0]
        ms = (time.perf_counter() - t0) * 1000
        dets = decode(out, ratio, pad, (w, h), conf if conf is not None else self.conf, self.iou)
        boxes = []
        for d in dets:
            label = self.classes[d["class_id"]] if d["class_id"] < len(self.classes) else str(d["class_id"])
            x0, y0, x1, y1 = d["box"]
            boxes.append(
                {
                    "label": label,
                    "confidence": round(d["confidence"], 4),
                    "bin": self.bins.get(label, "Inconnu"),
                    "box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                    "box_normalized": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
                }
            )
        counts: dict[str, int] = {}
        for b in boxes:
            counts[b["bin"]] = counts.get(b["bin"], 0) + 1
        return {
            "image_width": w,
            "image_height": h,
            "count": len(boxes),
            "detections": boxes,
            "bins_summary": counts,
            "inference_time_ms": round(ms, 2),
            "model_version": self.version,
        }
