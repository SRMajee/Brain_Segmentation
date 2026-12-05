"""Segmentation metrics: DSC, IoU, Hausdorff Distance 95% (HD95), and SA."""
from __future__ import annotations

import numpy as np
import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric, MeanIoU


def compute_binary_channel_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, list[float]]:
    """Compute per-channel DSC, IoU, and HD95 for (B, C, H, W, D) binary tensors."""
    dice_fn = DiceMetric(include_background=True, reduction="mean_batch", get_not_nans=False)
    iou_fn = MeanIoU(include_background=True, reduction="mean_batch", get_not_nans=False)
    hd95_fn = HausdorffDistanceMetric(include_background=True, percentile=95, reduction="mean_batch")

    dice_fn(y_pred=preds, y=targets)
    iou_fn(y_pred=preds, y=targets)
    hd95_fn(y_pred=preds, y=targets)

    dsc = dice_fn.aggregate().cpu().numpy().tolist()
    iou = iou_fn.aggregate().cpu().numpy().tolist()
    hd95 = hd95_fn.aggregate().cpu().numpy().tolist()
    return {"dsc": dsc, "iou": iou, "hd95": hd95}


def compute_multiclass_metrics(
    pred_labels: np.ndarray,
    gt_labels: np.ndarray,
    num_classes: int,
) -> dict[str, list[float]]:
    """Compute per-class DSC, IoU, and Segmentation Accuracy (SA) for integer 3D masks."""
    dsc_list, iou_list, sa_list = [], [], []
    eps = 1e-8
    for c in range(num_classes):
        p = pred_labels == c
        g = gt_labels == c
        inter = float(np.sum(p & g))
        p_sum = float(np.sum(p))
        g_sum = float(np.sum(g))
        dsc_list.append((2.0 * inter + eps) / (p_sum + g_sum + eps))
        iou_list.append((inter + eps) / (p_sum + g_sum - inter + eps))
        sa_list.append((inter + eps) / (g_sum + eps))
    return {"dsc": dsc_list, "iou": iou_list, "sa": sa_list}
