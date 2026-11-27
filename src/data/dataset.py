"""Préparation des données + Dataset PyTorch.

Usage (étape DVC `prepare`) :
    python -m src.data.dataset

1. Scanne data/raw/<classe>/*.jpg
2. Supprime les doublons exacts (hash MD5) AVANT le split -> évite qu'une même
   image se retrouve en train et en test (fuite de données).
3. Split stratifié train / val / test (70 / 15 / 15).
4. Écrit data/processed/{train,val,test}.csv, classes.json, stats.json.

Les augmentations ne s'appliquent qu'au train ; la normalisation utilise les
constantes ImageNet (aucune statistique calculée sur le test).
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.utils.common import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ROOT,
    load_json,
    load_params,
    save_json,
)
from src.data.validation import IMG_EXT, validate_image, validate_splits


# --------------------------------------------------------------------------- #
# Préparation des splits
# --------------------------------------------------------------------------- #
def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_images(raw_dir: Path) -> pd.DataFrame:
    rows = []
    for class_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for img in sorted(class_dir.rglob("*")):
            if img.suffix.lower() in IMG_EXT:
                rows.append({"path": str(img.relative_to(ROOT)), "label": class_dir.name})
    if not rows:
        raise FileNotFoundError(f"Aucune image trouvée dans {raw_dir}")
    return pd.DataFrame(rows)


def remove_corrupted_and_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    hashes, ok = [], []
    for p in df["path"]:
        full = ROOT / p
        valid = validate_image(full) is None
        ok.append(valid)
        hashes.append(_md5(full) if valid else None)
    df = df.assign(ok=ok, md5=hashes)
    n_corrupted = int((~df["ok"]).sum())
    df = df[df["ok"]]
    # doublons dans des classes différentes = label ambigu -> on les retire tous
    conflict = df.groupby("md5")["label"].nunique()
    conflict_hashes = set(conflict[conflict > 1].index)
    n_conflict = int(df["md5"].isin(conflict_hashes).sum())
    df = df[~df["md5"].isin(conflict_hashes)]
    n_before = len(df)
    df = df.drop_duplicates("md5")
    report = {
        "corrupted_removed": n_corrupted,
        "label_conflicts_removed": n_conflict,
        "duplicates_removed": n_before - len(df),
    }
    return df.drop(columns=["ok"]).reset_index(drop=True), report


def prepare_splits(raw_dir: Path, out_dir: Path, val_size: float, test_size: float, seed: int) -> dict:
    df = scan_images(raw_dir)
    n_raw = len(df)
    df, cleaning = remove_corrupted_and_duplicates(df)

    classes = sorted(df["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df["target"] = df["label"].map(class_to_idx)

    train_df, tmp_df = train_test_split(
        df, test_size=val_size + test_size, stratify=df["target"], random_state=seed
    )
    rel_test = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        tmp_df, test_size=rel_test, stratify=tmp_df["target"], random_state=seed
    )

    check = validate_splits({"train": train_df, "val": val_df, "test": test_df}, classes)
    if not check.ok:
        raise ValueError(f"Validation des splits échouée : {check.errors}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split.sort_values("path").to_csv(out_dir / f"{name}.csv", index=False)

    stats = {
        "n_raw": n_raw,
        **cleaning,
        "n_clean": len(df),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "class_counts_train": dict(Counter(train_df["label"])),
        "validation": check.as_dict(),
        "imbalance_ratio": round(
            max(Counter(train_df["label"]).values()) / min(Counter(train_df["label"]).values()), 2
        ),
    }
    save_json(classes, out_dir / "classes.json")
    save_json(stats, out_dir / "stats.json")
    return stats


# --------------------------------------------------------------------------- #
# Transforms + Dataset (import torch uniquement ici)
# --------------------------------------------------------------------------- #
def build_transforms(img_size: int, train: bool):
    import torch
    from torchvision.transforms import v2

    if train:
        return v2.Compose(
            [
                v2.RandomResizedCrop(img_size, scale=(0.6, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.RandomVerticalFlip(p=0.2),
                v2.RandAugment(num_ops=2, magnitude=9),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                v2.RandomErasing(p=0.2),
            ]
        )
    return v2.Compose(
        [
            v2.Resize(int(img_size * 256 / 224), antialias=True),
            v2.CenterCrop(img_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class WasteDataset:
    """Dataset map-style (DataLoader n'exige que __len__ / __getitem__).

    Défini au niveau du module (et non dans une fonction) pour être picklable : sous Windows,
    les workers du DataLoader sont lancés en mode "spawn" et doivent pouvoir sérialiser le dataset.
    Volontairement sans héritage de torch Dataset : ce module reste importable sans PyTorch (CI).
    """

    def __init__(self, csv_path: str | Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(ROOT / row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["target"])


def get_dataset_class():
    return WasteDataset


def build_dataloaders(processed_dir: Path, img_size: int, batch_size: int, num_workers: int):
    import torch
    from torch.utils.data import DataLoader

    WasteDataset = get_dataset_class()
    pin = torch.cuda.is_available()
    loaders = {}
    for split in ("train", "val", "test"):
        ds = WasteDataset(processed_dir / f"{split}.csv", build_transforms(img_size, split == "train"))
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin,
            drop_last=(split == "train"),
        )
    classes = load_json(processed_dir / "classes.json")
    return loaders, classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(ROOT / "params.yaml"))
    args = ap.parse_args()
    p = load_params(args.params)["data"]
    stats = prepare_splits(
        ROOT / p["raw_dir"], ROOT / p["processed_dir"], p["val_size"], p["test_size"], p["seed"]
    )
    print(
        f"[prepare] {stats['n_clean']} images propres "
        f"(doublons retirés: {stats['duplicates_removed']}) -> {stats['splits']} | "
        f"ratio déséquilibre: {stats['imbalance_ratio']}"
    )


if __name__ == "__main__":
    main()
