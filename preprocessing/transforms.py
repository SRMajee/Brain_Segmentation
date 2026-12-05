"""Unified 3D MRI preprocessing and label-mapping transforms (MONAI).

Track 1 (BrainWeb):
  Maps raw phantom labels to 5 classes:
    0: Background (includes any extra phantom classes >= 5)
    1: CSF
    2: GM
    3: WM
    4: Fat

Track 2 (BraTS2021):
  Converts raw labels {0, 1, 2, 4} into 3 binary channels:
    Channel 0 (WT - Whole Tumor):     label > 0 (1 | 2 | 4)
    Channel 1 (TC - Tumor Core):      label == 1 | label == 4
    Channel 2 (ET - Enhancing Tumor): label == 4
"""
from __future__ import annotations

from typing import Hashable, Mapping

import numpy as np
import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandSpatialCropd,
    Spacingd,
)


class MapBrainWebLabelsd(MapTransform):
    """Map BrainWeb raw labels to {0: BG, 1: CSF, 2: GM, 3: WM, 4: Fat}."""

    def __call__(self, data: Mapping[Hashable, object]) -> dict[Hashable, object]:
        d = dict(data)
        for key in self.key_iterator(d):
            lbl = d[key]
            if isinstance(lbl, torch.Tensor):
                out = torch.where(lbl > 4, torch.zeros_like(lbl), lbl).long()
            else:
                arr = np.asarray(lbl)
                out = np.where(arr > 4, 0, arr).astype(np.int64)
            d[key] = out
        return d


class ConvertToMultiChannelBratsd(MapTransform):
    """Convert BraTS2021 labels {1, 2, 4} to 3 binary channels [WT, TC, ET]."""

    def __call__(self, data: Mapping[Hashable, object]) -> dict[Hashable, object]:
        d = dict(data)
        for key in self.key_iterator(d):
            lbl = d[key]
            # lbl shape: (1, H, W, D) or (H, W, D)
            if isinstance(lbl, torch.Tensor):
                if lbl.ndim == 4 and lbl.shape[0] == 1:
                    lbl = lbl.squeeze(0)
                wt = (lbl > 0).float()
                tc = ((lbl == 1) | (lbl == 4)).float()
                et = (lbl == 4).float()
                d[key] = torch.stack([wt, tc, et], dim=0)
            else:
                arr = np.asarray(lbl)
                if arr.ndim == 4 and arr.shape[0] == 1:
                    arr = arr[0]
                wt = (arr > 0).astype(np.float32)
                tc = np.logical_or(arr == 1, arr == 4).astype(np.float32)
                et = (arr == 4).astype(np.float32)
                d[key] = np.stack([wt, tc, et], axis=0)
        return d


def get_track1_transforms(roi_size: tuple[int, int, int], is_train: bool = True) -> Compose:
    common = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        MapBrainWebLabelsd(keys=["label"]),
    ]
    if is_train:
        common += [
            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=roi_size,
                pos=2,
                neg=1,
                num_samples=1,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        ]
    common.append(EnsureTyped(keys=["image", "label"]))
    return Compose(common)


def get_track2_transforms(roi_size: tuple[int, int, int], is_train: bool = True) -> Compose:
    common = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        ConvertToMultiChannelBratsd(keys=["label"]),
    ]
    if is_train:
        common += [
            RandSpatialCropd(keys=["image", "label"], roi_size=roi_size, random_size=False),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        ]
    common.append(EnsureTyped(keys=["image", "label"]))
    return Compose(common)
