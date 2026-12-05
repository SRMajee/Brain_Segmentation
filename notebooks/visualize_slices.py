"""Generate 2D orthogonal slice overlays (Axial, Sagittal, Coronal):
Input MRI vs. Ground Truth vs. Model Prediction, saved to results/figures/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference

from data.datasets import build_dataloaders
from models.segresnet_3d import build_segresnet_3d


def save_orthogonal_figure(
    vol_3d: np.ndarray,
    gt_3d: np.ndarray,
    pred_3d: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    cx, cy, cz = [s // 2 for s in vol_3d.shape]
    slices = [
        ("Axial", vol_3d[:, :, cz], gt_3d[:, :, cz], pred_3d[:, :, cz]),
        ("Sagittal", vol_3d[cx, :, :], gt_3d[cx, :, :], pred_3d[cx, :, :]),
        ("Coronal", vol_3d[:, cy, :], gt_3d[:, cy, :], pred_3d[:, cy, :]),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    col_titles = ["Input MRI", "Ground Truth Overlay", "Prediction Overlay"]

    for r_idx, (plane, img_s, gt_s, pr_s) in enumerate(slices):
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.rot90(img_s), cmap="gray")
            if c_idx == 1:
                masked = np.ma.masked_where(gt_s == 0, gt_s)
                ax.imshow(np.rot90(masked), cmap="jet", alpha=0.55, interpolation="nearest")
            elif c_idx == 2:
                masked = np.ma.masked_where(pr_s == 0, pr_s)
                ax.imshow(np.rot90(masked), cmap="jet", alpha=0.55, interpolation="nearest")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11)
            if c_idx == 0:
                ax.set_ylabel(plane, fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["local", "lab", "kaggle"], default="local")
    parser.add_argument("--max_subjects", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Track 1 figure
    cfg1 = yaml.safe_load(Path("configs/track1_tissue.yaml").read_text(encoding="utf-8"))
    prof1 = cfg1["profiles"][args.profile]
    ckpt1 = Path(cfg1["output_dir"]) / "best.pth"
    if ckpt1.exists():
        _, _, test1 = build_dataloaders(
            1, Path(cfg1["data_dir"]), Path(cfg1["cache_dir"]),
            Path(cfg1["output_dir"]) / "splits_track1.json", tuple(prof1["roi_size"]), 1, 0, cfg1["seed"]
        )
        m1 = build_segresnet_3d(1, cfg1["num_classes"], prof1["init_filters"]).to(device)
        m1.load_state_dict(torch.load(ckpt1, map_location=device, weights_only=False)["model"])
        m1.eval()
        batch = next(iter(test1))
        with torch.no_grad():
            logits = sliding_window_inference(batch["image"].to(device), tuple(prof1["roi_size"]), prof1["sw_batch_size"], m1)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        save_orthogonal_figure(
            batch["image"].squeeze(0).squeeze(0).numpy(),
            batch["label"].squeeze(0).squeeze(0).numpy(),
            pred,
            "Track 1: Whole-Brain Tissue Segmentation (CSF / GM / WM / Fat)",
            Path("results/figures/track1_orthogonal.png"),
        )

    # Track 2 figure
    cfg2 = yaml.safe_load(Path("configs/track2_tumor.yaml").read_text(encoding="utf-8"))
    prof2 = cfg2["profiles"][args.profile]
    ckpt2 = Path(cfg2["output_dir"]) / "best.pth"
    if ckpt2.exists():
        _, _, test2 = build_dataloaders(
            2, Path(cfg2["data_dir"]), Path(cfg2["cache_dir"]),
            Path(cfg2["output_dir"]) / "splits_track2.json", tuple(prof2["roi_size"]), 1, 0, cfg2["seed"], args.max_subjects
        )
        m2 = build_segresnet_3d(cfg2["in_channels"], cfg2["out_channels"], prof2["init_filters"]).to(device)
        m2.load_state_dict(torch.load(ckpt2, map_location=device, weights_only=False)["model"])
        m2.eval()
        batch = next(iter(test2))
        with torch.no_grad():
            logits = sliding_window_inference(batch["image"].to(device), tuple(prof2["roi_size"]), prof2["sw_batch_size"], m2)
            probs = (torch.sigmoid(logits) > 0.5).squeeze(0).cpu().numpy()
        # Combine WT/TC/ET channels into integer display mask (1=WT, 2=TC, 3=ET)
        gt_np = batch["label"].squeeze(0).numpy()
        gt_disp = gt_np[0] + gt_np[1] + gt_np[2]
        pr_disp = probs[0] + probs[1] + probs[2]
        save_orthogonal_figure(
            batch["image"][0, 3].numpy(),  # FLAIR channel
            gt_disp,
            pr_disp,
            "Track 2: BraTS2021 Tumor Segmentation (WT / TC / ET on FLAIR)",
            Path("results/figures/track2_orthogonal.png"),
        )


if __name__ == "__main__":
    main()
