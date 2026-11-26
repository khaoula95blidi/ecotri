"""Ingestion de nouvelles données étiquetées (déclencheur du Continuous Training).

Les nouvelles images sont déposées dans data/incoming/<classe>/*.jpg (export d'un outil
d'annotation, retours utilisateurs corrigés, collecte terrain...). L'ingestion :
  1. valide chaque image (décodable, taille, format) et la classe (doit exister) ;
  2. écarte les doublons exacts (MD5) déjà présents dans le dataset brut ;
  3. copie les images acceptées dans data/raw/garbage_classification/<classe>/ ;
  4. archive le lot traité dans data/incoming/_archive/<horodatage>/ ;
  5. écrit un rapport JSON (reports/ingestion/<horodatage>.json).
Le versioning (`dvc add` + `dvc push`) est fait par le flow Prefect `ingestion` ou à la main.

Usage :
    python -m src.data.ingest                       # data/incoming -> data/raw/garbage_classification
    python -m src.data.ingest --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src.data.validation import IMG_EXT, validate_image
from src.utils.common import REPORTS_DIR, ROOT, load_params, save_json

INCOMING_DIR = ROOT / "data" / "incoming"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def existing_hashes(raw_dir: Path) -> set[str]:
    return {md5_file(p) for p in raw_dir.rglob("*") if p.suffix.lower() in IMG_EXT}


def ingest(
    incoming: Path, raw_dir: Path, dry_run: bool = False, archive: bool = True, report_dir: Path | None = None
) -> dict:
    """Valide et fusionne un lot d'images ; retourne un rapport détaillé."""
    classes = sorted(p.name for p in raw_dir.iterdir() if p.is_dir()) if raw_dir.exists() else []
    known = existing_hashes(raw_dir) if raw_dir.exists() else set()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {"timestamp": stamp, "accepted": 0, "duplicates": 0, "rejected": [], "per_class": {}}

    batch_dirs = [d for d in sorted(incoming.iterdir()) if d.is_dir() and not d.name.startswith("_")] if incoming.exists() else []
    for class_dir in batch_dirs:
        label = class_dir.name
        files = [p for p in sorted(class_dir.rglob("*")) if p.is_file()]
        if classes and label not in classes:
            report["rejected"] += [{"file": str(p.relative_to(incoming)), "reason": f"classe inconnue '{label}'"} for p in files]
            continue
        for img in files:
            reason = validate_image(img)
            if reason:
                report["rejected"].append({"file": str(img.relative_to(incoming)), "reason": reason})
                continue
            digest = md5_file(img)
            if digest in known:
                report["duplicates"] += 1
                continue
            known.add(digest)
            report["accepted"] += 1
            report["per_class"][label] = report["per_class"].get(label, 0) + 1
            if not dry_run:
                dest = raw_dir / label / f"inc_{stamp}_{digest[:10]}{img.suffix.lower()}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img, dest)

    if not dry_run and archive and batch_dirs:
        arch = incoming / "_archive" / stamp
        arch.mkdir(parents=True, exist_ok=True)
        for d in batch_dirs:
            shutil.move(str(d), str(arch / d.name))
    report["rejected_count"] = len(report["rejected"])
    if not dry_run:
        save_json(report, (report_dir or REPORTS_DIR / "ingestion") / f"{stamp}.json")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incoming", default=str(INCOMING_DIR))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    raw = ROOT / load_params()["data"]["raw_dir"]
    rep = ingest(Path(args.incoming), raw, dry_run=args.dry_run)
    print(
        f"[ingest] acceptées={rep['accepted']} doublons={rep['duplicates']} rejetées={rep['rejected_count']} "
        f"par classe={rep['per_class']}"
    )


if __name__ == "__main__":
    main()
