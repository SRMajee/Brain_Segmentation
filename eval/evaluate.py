"""Evaluate Track 1 & Track 2 models using 3D sliding-window inference
and generate results/benchmark_summary.csv and results/benchmark_summary.md.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference

from data.datasets import build_dataloaders
from eval.metrics import compute_binary_channel_metrics, compute_multiclass_metrics
from models.segresnet_3d import build_segresnet_3d


def eval_track1_segresnet(cfg: dict, prof: dict, out_dir: Path, device: torch.device) -> dict | None:
    ckpt_path = out_dir / "best.pth"
    if not ckpt_path.exists():
        return None
    _, _, test_loader = build_dataloaders(
        track=1,
        data_dir=Path(cfg["data_dir"]),
        cache_dir=Path(cfg["cache_dir"]),
        split_path=out_dir / "splits_track1.json",
        roi_size=tuple(prof["roi_size"]),
        batch_size=1,
        num_workers=0,
        seed=cfg["seed"],
    )
    model = build_segresnet_3d(1, cfg["num_classes"], prof["init_filters"]).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
    model.eval()

    dsc_all, iou_all, sa_all = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            imgs = batch["image"].to(device)
            lbls = batch["label"].squeeze(0).squeeze(0).numpy().astype(np.int64)
            logits = sliding_window_inference(imgs, tuple(prof["roi_size"]), prof["sw_batch_size"], model, overlap=0.25)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.int64)
            m = compute_multiclass_metrics(pred, lbls, cfg["num_classes"])
            dsc_all.append(np.mean(m["dsc"][1:]))
            iou_all.append(np.mean(m["iou"][1:]))
            sa_all.append(np.mean(m["sa"][1:]))

    return {
        "track": "Track 1 (Tissue)",
        "model": "SegResNet-3D",
        "dsc": round(float(np.mean(dsc_all)), 4),
        "iou": round(float(np.mean(iou_all)), 4),
        "sa": round(float(np.mean(sa_all)), 4),
        "hd95": "-",
        "vpc": "-",
        "vpe": "-",
    }


def eval_track2_segresnet(cfg: dict, prof: dict, out_dir: Path, device: torch.device, max_subjects: int | None = None) -> dict | None:
    ckpt_path = out_dir / "best.pth"
    if not ckpt_path.exists():
        return None
    _, _, test_loader = build_dataloaders(
        track=2,
        data_dir=Path(cfg["data_dir"]),
        cache_dir=Path(cfg["cache_dir"]),
        split_path=out_dir / "splits_track2.json",
        roi_size=tuple(prof["roi_size"]),
        batch_size=1,
        num_workers=0,
        seed=cfg["seed"],
        max_subjects=max_subjects,
    )
    model = build_segresnet_3d(cfg["in_channels"], cfg["out_channels"], prof["init_filters"]).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model"])
    model.eval()

    dsc_all, iou_all, hd_all = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            imgs = batch["image"].to(device)
            lbls = batch["label"].to(device)
            logits = sliding_window_inference(imgs, tuple(prof["roi_size"]), prof["sw_batch_size"], model, overlap=0.25)
            preds = (torch.sigmoid(logits) > 0.5).float()
            m = compute_binary_channel_metrics(preds, lbls)
            dsc_all.append(np.nanmean(m["dsc"]))
            iou_all.append(np.nanmean(m["iou"]))
            hd_all.append(np.nanmean(m["hd95"]))

    return {
        "track": "Track 2 (Tumor)",
        "model": "SegResNet-3D (WT/TC/ET)",
        "dsc": round(float(np.nanmean(dsc_all)), 4),
        "iou": round(float(np.nanmean(iou_all)), 4),
        "sa": "-",
        "hd95": round(float(np.nanmean(hd_all)), 2),
        "vpc": "-",
        "vpe": "-",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["local", "lab", "kaggle"], default="local")
    parser.add_argument("--max_subjects", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg1 = yaml.safe_load(Path("configs/track1_tissue.yaml").read_text(encoding="utf-8"))
    cfg2 = yaml.safe_load(Path("configs/track2_tumor.yaml").read_text(encoding="utf-8"))

    rows = []
    fuzzy_json = Path(cfg1["output_dir"]) / "fuzzy_results.json"
    if fuzzy_json.exists():
        for r in json.loads(fuzzy_json.read_text(encoding="utf-8")):
            rows.append({**r, "hd95": "-"})

    t1_row = eval_track1_segresnet(cfg1, cfg1["profiles"][args.profile], Path(cfg1["output_dir"]), device)
    if t1_row:
        rows.append(t1_row)

    t2_row = eval_track2_segresnet(cfg2, cfg2["profiles"][args.profile], Path(cfg2["output_dir"]), device, max_subjects=args.max_subjects)
    if t2_row:
        rows.append(t2_row)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    fields = ["track", "model", "dsc", "iou", "hd95", "sa", "vpc", "vpe"]

    csv_path = results_dir / "benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "-") for k in fields})

    md_lines = [
        "# 3D Brain MRI Segmentation — Benchmark Summary\n",
        "| Track | Model | DSC | IoU | HD95 | SA | Vpc | Vpe |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['track']} | {r['model']} | {r['dsc']} | {r['iou']} | {r.get('hd95', '-')} | {r.get('sa', '-')} | {r.get('vpc', '-')} | {r.get('vpe', '-')} |"
        )
    md_path = results_dir / "benchmark_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
