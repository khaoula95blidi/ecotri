"""Évalue n'importe quel checkpoint PyTorch sur le TEST (même split que le modèle final).

Sert à comparer une baseline au modèle final sur exactement les mêmes images.

Usage :
    python scripts/eval_checkpoint.py models/baseline/best.pt
    python scripts/eval_checkpoint.py models/best.pt --out reports/final_test.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from src.data.dataset import build_dataloaders  # noqa: E402
from src.models.evaluate import load_checkpoint, predict_torch  # noqa: E402
from src.utils.common import load_params, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", help="fichier JSON de sortie (défaut : à côté du checkpoint)")
    args = ap.parse_args()
    params = load_params()
    model, ckpt = load_checkpoint(Path(args.checkpoint))
    loaders, _ = build_dataloaders(
        ROOT / params["data"]["processed_dir"], ckpt["img_size"], 64, params["train"]["num_workers"]
    )
    probs, y = predict_torch(model, loaders["test"])
    pred = probs.argmax(1)
    labels = list(range(len(ckpt["classes"])))
    res = {
        "checkpoint": args.checkpoint,
        "architecture": ckpt["model_name"],
        "test_accuracy": float(accuracy_score(y, pred)),
        "test_f1_macro": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "n_test": int(len(y)),
    }
    out = Path(args.out) if args.out else Path(args.checkpoint).with_name("test_metrics.json")
    save_json(res, out)
    print(res)


if __name__ == "__main__":
    main()
