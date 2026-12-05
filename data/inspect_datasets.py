"""Inspect Track 1 (BrainWeb) and Track 2 (BraTS2021) NIfTI volumes:
shapes, voxel spacing (pixdim), and unique label values.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def inspect_nifti(path: Path) -> tuple[tuple[int, ...], tuple[float, ...], np.ndarray]:
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    spacing = tuple(round(float(x), 3) for x in img.header.get_zooms()[:3])
    return data.shape, spacing, data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--brainweb_dir", type=Path, default=Path("Datasets/BrainWeb"))
    parser.add_argument(
        "--brats_dir",
        type=Path,
        default=Path("Datasets/BraTS2021_Training_Data/BraTS2021_Training_Data"),
    )
    parser.add_argument("--num_brats", type=int, default=3)
    args = parser.parse_args()

    print("=== TRACK 1: BrainWeb ===")
    manifest = args.brainweb_dir / "manifest.json"
    if manifest.exists():
        records = json.loads(manifest.read_text(encoding="utf-8"))
        print(f"Found {len(records)} BrainWeb volumes (source={records[0].get('source')})")
        img_shape, img_sp, _ = inspect_nifti(Path(records[0]["image"]))
        lbl_shape, lbl_sp, lbl_data = inspect_nifti(Path(records[0]["label"]))
        print(f"  Sample image shape: {img_shape}, spacing: {img_sp}")
        print(f"  Label shape:        {lbl_shape}, spacing: {lbl_sp}")
        print(f"  Unique raw labels:  {np.unique(lbl_data).tolist()}")
    else:
        print(f"  [MISSING] {manifest} not found. Run data/download_brainweb.py first.")

    print("\n=== TRACK 2: BraTS2021 ===")
    if args.brats_dir.exists():
        subjects = sorted([p for p in args.brats_dir.iterdir() if p.is_dir()])
        print(f"Found {len(subjects)} BraTS2021 subjects in {args.brats_dir}")
        for subj in subjects[: args.num_brats]:
            sid = subj.name
            t1_path = subj / f"{sid}_t1.nii.gz"
            seg_path = subj / f"{sid}_seg.nii.gz"
            if t1_path.exists() and seg_path.exists():
                t1_shape, t1_sp, _ = inspect_nifti(t1_path)
                seg_shape, seg_sp, seg_data = inspect_nifti(seg_path)
                print(f"  {sid}: T1 shape={t1_shape}, spacing={t1_sp} | seg unique={np.unique(seg_data).tolist()}")
            else:
                print(f"  {sid}: missing expected *_t1.nii.gz or *_seg.nii.gz")
    else:
        print(f"  [MISSING] {args.brats_dir} not found.")


if __name__ == "__main__":
    main()
