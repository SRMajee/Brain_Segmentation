"""Track 1 Training & Baseline Runner: Whole-Brain Tissue Segmentation (BrainWeb).

Runs:
  1. Unsupervised Fuzzy Entropy Clustering (FMFCM & FCMGsLE) on validation/test volumes.
  2. Supervised 3D SegResNet with AMP, gradient accumulation, and resumable checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from scipy.optimize import linear_sum_assignment

from data.datasets import build_dataloaders
from eval.metrics import compute_multiclass_metrics
from models.fuzzy_entropy_fcm import fuzzy_entropy_segment_3d
from models.segresnet_3d import build_segresnet_3d


def run_fuzzy_baselines(cfg: dict, split_path: Path, out_dir: Path) -> list[dict]:
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    eval_records = splits["val"] + splits["test"]
    fcfg = cfg["fuzzy_clustering"]
    results = []

    for mode in ["fmfcm", "fcmgsle"]:
        m_cfg = fcfg[mode]
        dsc_all, iou_all, sa_all, vpc_all, vpe_all = [], [], [], [], []
        for rec in eval_records:
            vol = nib.load(rec["image"]).get_fdata().astype(np.float32)
            gt = np.where(nib.load(rec["label"]).get_fdata() > 4, 0, nib.load(rec["label"]).get_fdata()).astype(np.int64)
            pred, _, vpc, vpe = fuzzy_entropy_segment_3d(
                vol,
                n_clusters=fcfg["n_clusters"],
                m=fcfg["m"],
                alpha=fcfg["alpha"],
                p=m_cfg["p"],
                q=m_cfg["q"],
                max_iter=fcfg["max_iter"],
                tol=fcfg["tol"],
                mode=mode,
            )
            # Hungarian matching to align unsupervised cluster IDs to GT classes
            n_cls = cfg["num_classes"]
            cm = np.zeros((n_cls, n_cls), dtype=np.int64)
            for c_pred in range(n_cls):
                for c_gt in range(n_cls):
                    cm[c_pred, c_gt] = int(np.sum((pred == c_pred) & (gt == c_gt)))
            row_ind, col_ind = linear_sum_assignment(-cm)
            remap = np.zeros(n_cls, dtype=np.int64)
            for r, c in zip(row_ind, col_ind):
                remap[r] = c
            pred = remap[pred]
            metrics = compute_multiclass_metrics(pred, gt, n_cls)
            dsc_all.append(np.mean(metrics["dsc"][1:]))  # mean over CSF, GM, WM, Fat
            iou_all.append(np.mean(metrics["iou"][1:]))
            sa_all.append(np.mean(metrics["sa"][1:]))
            vpc_all.append(vpc)
            vpe_all.append(vpe)

        row = {
            "track": "Track 1 (Tissue)",
            "model": mode.upper(),
            "dsc": round(float(np.mean(dsc_all)), 4),
            "iou": round(float(np.mean(iou_all)), 4),
            "sa": round(float(np.mean(sa_all)), 4),
            "vpc": round(float(np.mean(vpc_all)), 4),
            "vpe": round(float(np.mean(vpe_all)), 4),
        }
        results.append(row)
        print(f"[{mode.upper()}] DSC={row['dsc']:.4f} | IoU={row['iou']:.4f} | SA={row['sa']:.4f} | Vpc={row['vpc']:.4f} | Vpe={row['vpe']:.4f}")

    (out_dir / "fuzzy_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/track1_tissue.yaml"))
    parser.add_argument("--profile", choices=["local", "lab", "kaggle"], default="local")
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--max_subjects", type=int, default=None)
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prof = cfg["profiles"][args.profile]
    data_dir = args.data_dir or Path(cfg["data_dir"])
    out_dir = args.output_dir or Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    set_determinism(seed=cfg["seed"])

    split_path = out_dir / "splits_track1.json"
    train_loader, val_loader, _ = build_dataloaders(
        track=1,
        data_dir=data_dir,
        cache_dir=Path(cfg["cache_dir"]),
        split_path=split_path,
        roi_size=tuple(prof["roi_size"]),
        batch_size=prof["batch_size"],
        num_workers=prof["num_workers"],
        seed=cfg["seed"],
        max_subjects=args.max_subjects,
    )

    print("=== Running Track 1 Unsupervised Fuzzy Baselines ===")
    run_fuzzy_baselines(cfg, split_path, out_dir)

    print("\n=== Training Track 1 SegResNet ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_segresnet_3d(in_channels=1, out_channels=cfg["num_classes"], init_filters=prof["init_filters"]).to(device)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=prof["lr"], weight_decay=1e-5)
    scaler = torch.GradScaler("cuda", enabled=(prof["amp"] and device.type == "cuda"))

    start_epoch = 0
    best_loss = float("inf")
    last_ckpt = out_dir / "last.pth"
    best_ckpt = out_dir / "best.pth"
    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_loss", best_loss)

    epochs = 1 if args.smoke_test else prof["epochs"]
    accum = prof["grad_accum_steps"]

    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for step, batch in enumerate(train_loader):
            imgs = batch["image"].to(device)
            lbls = batch["label"].to(device)
            with torch.autocast(device_type=device.type, enabled=prof["amp"]):
                logits = model(imgs)
                loss = loss_fn(logits, lbls) / accum
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.item()) * accum
            if args.smoke_test and step >= 1:
                break

        avg_loss = epoch_loss / max(1, (2 if args.smoke_test else len(train_loader)))
        print(f"Epoch {epoch + 1}/{epochs} | Train Loss: {avg_loss:.4f}")
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_loss": min(best_loss, avg_loss),
        }
        torch.save(state, last_ckpt)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(state, best_ckpt)


if __name__ == "__main__":
    main()
