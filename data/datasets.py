"""Unified Dataset & DataLoader builders using MONAI PersistentDataset."""
from __future__ import annotations

import json
from pathlib import Path

from monai.data import DataLoader, PersistentDataset

from data.splits import make_splits
from preprocessing.transforms import get_track1_transforms, get_track2_transforms


def load_track1_records(data_dir: Path, max_subjects: int | None = None) -> list[dict]:
    manifest = data_dir / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}. Run `python data/download_brainweb.py` first.")
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if max_subjects is not None:
        records = records[:max_subjects]
    return records


def load_track2_records(
    data_dir: Path,
    modalities: list[str] = ("t1", "t1ce", "t2", "flair"),
    max_subjects: int | None = None,
) -> list[dict]:
    subjects = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    records = []
    for subj in subjects:
        sid = subj.name
        imgs = [str(subj / f"{sid}_{mod}.nii.gz") for mod in modalities]
        seg = str(subj / f"{sid}_seg.nii.gz")
        if all(Path(p).exists() for p in imgs) and Path(seg).exists():
            records.append({"subject_id": sid, "image": imgs, "label": seg})
    if max_subjects is not None:
        records = records[:max_subjects]
    return records


def build_dataloaders(
    track: int,
    data_dir: Path,
    cache_dir: Path,
    split_path: Path,
    roi_size: tuple[int, int, int],
    batch_size: int = 1,
    num_workers: int = 0,
    seed: int = 42,
    max_subjects: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    if track == 1:
        records = load_track1_records(data_dir, max_subjects=max_subjects)
        train_tf = get_track1_transforms(roi_size, is_train=True)
        val_tf = get_track1_transforms(roi_size, is_train=False)
    else:
        records = load_track2_records(data_dir, max_subjects=max_subjects)
        train_tf = get_track2_transforms(roi_size, is_train=True)
        val_tf = get_track2_transforms(roi_size, is_train=False)

    splits = make_splits(records, split_path, seed=seed)
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PersistentDataset(splits["train"], transform=train_tf, cache_dir=cache_dir / "train")
    val_ds = PersistentDataset(splits["val"], transform=val_tf, cache_dir=cache_dir / "val")
    test_ds = PersistentDataset(splits["test"], transform=val_tf, cache_dir=cache_dir / "test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
