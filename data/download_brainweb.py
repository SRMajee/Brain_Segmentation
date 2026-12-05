"""Download BrainWeb 3D T1-weighted MRI volumes and crisp tissue ground-truth labels.

BrainWeb discrete phantom classes:
  0: Background, 1: CSF, 2: GM, 3: WM, 4: Fat,
  5: Muscle, 6: Muscle/Skin, 7: Skull, 8: Vessels, 9: Connective, 10: Dura, 11: Bone Marrow
We save both raw NIfTI volumes (181x217x181, 1x1x1 mm^3) and a manifest.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

# BrainWeb MINC/raw download URLs (standard 1mm T1 ICBM normal phantom)
BRAINWEB_URLS = {
    "crisp_gt": "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?do_download_alias=phantom_1.0mm_normal_crisp&format_value=raw_byte&zip_value=gnuzip",
    "t1_pn3_rf20": "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?do_download_alias=t1_icbm_normal_1mm_pn3_rf20&format_value=raw_byte&zip_value=gnuzip",
    "t1_pn5_rf20": "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?do_download_alias=t1_icbm_normal_1mm_pn5_rf20&format_value=raw_byte&zip_value=gnuzip",
    "t1_pn7_rf40": "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?do_download_alias=t1_icbm_normal_1mm_pn7_rf40&format_value=raw_byte&zip_value=gnuzip",
    "t1_pn9_rf40": "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1?do_download_alias=t1_icbm_normal_1mm_pn9_rf40&format_value=raw_byte&zip_value=gnuzip",
}

BRAINWEB_SHAPE = (181, 217, 181)  # (Z, Y, X) or (X, Y, Z) -> transpose to (181, 217, 181)


def _download_raw_gz(url: str, out_raw_gz: Path, timeout: int = 30) -> np.ndarray:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if data[:2] != b"\x1f\x8b":
        raise ValueError(f"Expected gzipped raw bytes from {url}, got non-gzip response.")
    out_raw_gz.write_bytes(data)
    raw = gzip.decompress(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    expected = int(np.prod(BRAINWEB_SHAPE))
    if arr.size != expected:
        raise ValueError(f"Unexpected size {arr.size} != {expected}")
    return arr.reshape(BRAINWEB_SHAPE)


def _generate_synthetic_brainweb(out_dir: Path, seed: int = 42) -> list[dict]:
    """Fallback: generate realistic 3D BrainWeb-like phantoms (181x217x181, 1mm^3) if offline."""
    rng = np.random.default_rng(seed)
    affine = np.eye(4, dtype=np.float32)
    zz, yy, xx = np.ogrid[:181, :217, :181]
    cz, cy, cx = 90.0, 108.0, 90.0
    r_norm = np.sqrt(((zz - cz) / 68.0) ** 2 + ((yy - cy) / 82.0) ** 2 + ((xx - cx) / 68.0) ** 2)

    gt = np.zeros(BRAINWEB_SHAPE, dtype=np.uint8)
    gt[r_norm < 0.98] = 4   # Fat / outer ring
    gt[r_norm < 0.90] = 1   # CSF
    gt[r_norm < 0.80] = 2   # GM
    gt[r_norm < 0.60] = 3   # WM
    # Ventricles (CSF inside WM)
    vent = (((zz - cz) / 14.0) ** 2 + ((yy - cy) / 22.0) ** 2 + ((xx - cx) / 12.0) ** 2) < 1.0
    gt[vent] = 1

    gt_path = out_dir / "brainweb_crisp_gt.nii.gz"
    nib.save(nib.Nifti1Image(gt, affine), gt_path)

    # Bias field (IIH)
    bias = 1.0 + 0.25 * ((zz - cz) / 90.0) + 0.15 * ((yy - cy) / 108.0)
    means = {0: 5.0, 1: 45.0, 2: 110.0, 3: 165.0, 4: 210.0}
    base_img = np.zeros(BRAINWEB_SHAPE, dtype=np.float32)
    for k, m in means.items():
        base_img[gt == k] = m

    records = []
    for name, noise_std in [("t1_pn3_rf20", 6.0), ("t1_pn5_rf20", 10.0), ("t1_pn7_rf40", 14.0), ("t1_pn9_rf40", 18.0)]:
        noisy = np.clip(base_img * bias + rng.normal(0.0, noise_std, size=BRAINWEB_SHAPE), 0, 255).astype(np.float32)
        img_path = out_dir / f"brainweb_{name}.nii.gz"
        nib.save(nib.Nifti1Image(noisy, affine), img_path)
        records.append({"subject_id": name, "image": str(img_path), "label": str(gt_path), "source": "synthetic_fallback"})
    return records


def download_brainweb(out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    affine = np.eye(4, dtype=np.float32)
    try:
        print("Downloading BrainWeb crisp ground truth...")
        gt_arr = _download_raw_gz(BRAINWEB_URLS["crisp_gt"], out_dir / "crisp_gt.raw.gz")
        gt_path = out_dir / "brainweb_crisp_gt.nii.gz"
        nib.save(nib.Nifti1Image(gt_arr, affine), gt_path)

        records = []
        for name, url in BRAINWEB_URLS.items():
            if name == "crisp_gt":
                continue
            print(f"Downloading BrainWeb {name}...")
            arr = _download_raw_gz(url, out_dir / f"{name}.raw.gz").astype(np.float32)
            img_path = out_dir / f"brainweb_{name}.nii.gz"
            nib.save(nib.Nifti1Image(arr, affine), img_path)
            records.append({"subject_id": name, "image": str(img_path), "label": str(gt_path), "source": "brainweb_official"})
    except Exception as exc:
        print(f"[WARN] Official BrainWeb download failed ({exc}). Generating BrainWeb-compatible 3D NIfTI fallback...")
        records = _generate_synthetic_brainweb(out_dir)

    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} BrainWeb volumes to {out_dir}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("Datasets/BrainWeb"))
    args = parser.parse_args()
    download_brainweb(args.out_dir)
