"""Tests unitaires des composants DONNÉES : nettoyage, split sans fuite, validation, ingestion."""

from __future__ import annotations

import pandas as pd
import pytest
from PIL import Image

from src.data import dataset as ds
from src.data.ingest import ingest
from src.data.validation import validate_image, validate_splits

CLASSES = ["battery", "paper", "plastic"]


def _img(path, color, size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


@pytest.fixture
def raw_dataset(tmp_path, monkeypatch):
    """3 classes x 20 images uniques + 1 doublon exact, 1 conflit de label, 1 fichier corrompu."""
    monkeypatch.setattr(ds, "ROOT", tmp_path)
    raw = tmp_path / "data" / "raw" / "garbage"
    for c_idx, c in enumerate(CLASSES):
        for i in range(20):
            _img(raw / c / f"{i}.png", (c_idx * 80, i * 10, 50))
    _img(raw / "paper" / "dup.png", (80, 0, 50))  # doublon exact de paper/0.png
    _img(raw / "battery" / "conflict.png", (200, 200, 200))
    _img(raw / "plastic" / "conflict.png", (200, 200, 200))  # même image, 2 labels -> retirée
    (raw / "plastic" / "broken.jpg").write_bytes(b"not an image")
    return raw


def test_prepare_splits_cleans_and_has_no_leakage(raw_dataset, tmp_path):
    out = tmp_path / "data" / "processed"
    stats = ds.prepare_splits(raw_dataset, out, val_size=0.15, test_size=0.15, seed=42)
    assert stats["corrupted_removed"] == 1
    assert stats["label_conflicts_removed"] == 2
    assert stats["duplicates_removed"] == 1
    assert stats["n_clean"] == 60
    assert stats["validation"]["ok"] is True
    splits = {s: pd.read_csv(out / f"{s}.csv") for s in ("train", "val", "test")}
    assert sum(len(d) for d in splits.values()) == 60
    assert not (set(splits["train"]["md5"]) & set(splits["test"]["md5"]))
    for d in splits.values():
        assert set(d["label"]) == set(CLASSES)  # stratification


def test_prepare_splits_is_deterministic(raw_dataset, tmp_path):
    a = ds.prepare_splits(raw_dataset, tmp_path / "p1", 0.15, 0.15, 42)
    b = ds.prepare_splits(raw_dataset, tmp_path / "p2", 0.15, 0.15, 42)
    assert a["splits"] == b["splits"]
    assert pd.read_csv(tmp_path / "p1" / "test.csv").equals(pd.read_csv(tmp_path / "p2" / "test.csv"))


def test_validate_image_rejections(tmp_path):
    ok, small, bad, txt = tmp_path / "ok.png", tmp_path / "small.png", tmp_path / "bad.jpg", tmp_path / "a.txt"
    _img(ok, "red")
    _img(small, "red", (10, 10))
    bad.write_bytes(b"\xff\xd8garbage")
    txt.write_text("x")
    assert validate_image(ok) is None
    assert "petite" in validate_image(small)
    assert "corrompue" in validate_image(bad)
    assert "extension" in validate_image(txt)


def test_validate_splits_detects_leakage_and_missing_class():
    tr = pd.DataFrame({"path": ["a", "b", "c"], "label": ["x", "y", "y"]})
    te = pd.DataFrame({"path": ["a"], "label": ["x"]})
    rep = validate_splits({"train": tr, "test": te}, ["x", "y"])
    assert not rep.ok
    assert any("fuite" in e for e in rep.errors)
    assert any("classes absentes" in e for e in rep.errors)


def test_ingest_accepts_new_rejects_bad_and_duplicates(tmp_path):
    raw, inc = tmp_path / "raw", tmp_path / "incoming"
    _img(raw / "paper" / "0.png", (1, 2, 3))
    (raw / "plastic").mkdir(parents=True)
    _img(inc / "paper" / "new.png", (9, 9, 9))
    _img(inc / "paper" / "same.png", (1, 2, 3))  # doublon d'une image existante
    _img(inc / "unknown" / "x.png", (5, 5, 5))  # classe inconnue
    (inc / "plastic").mkdir(parents=True)
    (inc / "plastic" / "broken.png").write_bytes(b"nope")
    rep = ingest(inc, raw, dry_run=False, report_dir=tmp_path / "reports")
    assert rep["accepted"] == 1 and rep["duplicates"] == 1 and rep["rejected_count"] == 2
    assert len(list((raw / "paper").glob("*.png"))) == 2
    assert (inc / "_archive").exists() and not (inc / "paper").exists()
    assert len(list((tmp_path / "reports").glob("*.json"))) == 1


def test_ingest_dry_run_changes_nothing(tmp_path):
    raw, inc = tmp_path / "raw", tmp_path / "incoming"
    _img(raw / "paper" / "0.png", (1, 2, 3))
    _img(inc / "paper" / "new.png", (9, 9, 9))
    rep = ingest(inc, raw, dry_run=True)
    assert rep["accepted"] == 1
    assert len(list((raw / "paper").iterdir())) == 1 and (inc / "paper" / "new.png").exists()
