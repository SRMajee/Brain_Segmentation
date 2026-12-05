"""MONAI SegResNet 3D wrapper for Track 1 (Tissue) and Track 2 (Tumor)."""
from __future__ import annotations

from monai.networks.nets import SegResNet


def build_segresnet_3d(
    in_channels: int,
    out_channels: int,
    init_filters: int = 16,
) -> SegResNet:
    return SegResNet(
        spatial_dims=3,
        init_filters=init_filters,
        in_channels=in_channels,
        out_channels=out_channels,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        upsample_mode="deconv",
    )
