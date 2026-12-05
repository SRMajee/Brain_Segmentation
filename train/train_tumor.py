"""Track 2 Training: BraTS2021 Brain Tumor Segmentation (WT, TC, ET)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from monai.losses import DiceLoss
from monai.utils import set_determinism

from data.datasets import build_dataloaders
from models.segresnet_3d import build_segresnet_3d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/track2_tumor.yaml"))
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

    max_subj = args.max_subjects or (6 if args.smoke_test else None)
    split_path = out_dir / "splits_track2.json"
    train_loader, _, _ = build_dataloaders(
        track=2,
        data_dir=data_dir,
        cache_dir=Path(cfg["cache_dir"]),
        split_path=split_path,
        roi_size=tuple(prof["roi_size"]),
        batch_size=prof["batch_size"],
        num_workers=prof["num_workers"],
        seed=cfg["seed"],
        max_subjects=max_subj,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_segresnet_3d(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        init_filters=prof["init_filters"],
    ).to(device)

    dice_loss = DiceLoss(sigmoid=True)
    bce_loss = nn.BCEWithLogitsLoss()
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

    print("=== Training Track 2 SegResNet (BraTS2021 WT/TC/ET) ===")
    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for step, batch in enumerate(train_loader):
            imgs = batch["image"].to(device)
            lbls = batch["label"].to(device)
            with torch.autocast(device_type=device.type, enabled=prof["amp"]):
                logits = model(imgs)
                loss = (dice_loss(logits, lbls) + bce_loss(logits, lbls)) / accum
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
