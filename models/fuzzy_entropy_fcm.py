"""Vectorized 3D Fuzzy Entropy Clustering for Brain MRI Tissue Segmentation.

Implements both attached research papers using 3x3x3 3D neighborhood operations
via scipy.ndimage.uniform_filter (zero Python triple-nested voxel loops):
  - FMFCM (Ray & Sing, InCACCT 2024): Global + Local Membership Functions with
    class-level possibility parameter and local fuzzy entropy.
  - FCMGsLE (Mahata & Sing, Applied Soft Computing 2020): Global + Spatially
    Constrained Likelihood-based Local Entropies.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def fuzzy_entropy_segment_3d(
    volume: np.ndarray,
    n_clusters: int = 5,
    m: float = 2.5,
    alpha: float = 0.5,
    p: float = 1.0,
    q: float = 3.0,
    max_iter: int = 15,
    tol: float = 1e-3,
    mode: str = "fcmgsle",
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Segment a 3D MRI volume into `n_clusters` tissues.

    Returns:
        labels: (H, W, D) int64 cluster assignments
        final_mf: (C, H, W, D) float32 final membership probabilities
        vpc: Partition Coefficient (closer to 1.0 is better)
        vpe: Partition Entropy (closer to 0.0 is better)
    """
    vol = volume.astype(np.float32)
    eps = 1e-8
    v_min, v_max = float(vol.min()), float(vol.max())
    if v_max > v_min:
        vol_norm = (vol - v_min) / (v_max - v_min)
    else:
        vol_norm = vol.copy()

    # Quantile-based cluster center initialization
    centers = np.quantile(vol_norm, np.linspace(0.05, 0.95, n_clusters)).astype(np.float32)

    # Local mean image over 3x3x3 neighborhood
    mean_vol = uniform_filter(vol_norm, size=3, mode="nearest")

    # Initialize global (mu) and local (u) membership functions
    dists = np.stack([(vol_norm - c) ** 2 + eps for c in centers], axis=0)  # (C, H, W, D)
    inv_d = dists ** (-1.0 / (m - 1.0))
    mu = inv_d / (np.sum(inv_d, axis=0, keepdims=True) + eps)
    u = mu.copy()

    for _ in range(max_iter):
        prev_centers = centers.copy()

        # 1. Global membership update (mu)
        d2 = np.stack([(vol_norm - c) ** 2 + eps for c in centers], axis=0)
        if mode == "fcmgsle":
            # Incorporate global entropy regularization term
            ent_g = np.clip(-np.log(np.clip(mu ** m, eps, 1.0)) - 1.0, 0.0, 10.0)
            term_g = np.maximum(alpha * (d2 + 0.05 * ent_g), eps)
        else:
            term_g = np.maximum(d2, eps)
        inv_g = term_g ** (-1.0 / (m - 1.0))
        mu = inv_g / (np.sum(inv_g, axis=0, keepdims=True) + eps)

        # 2. 3x3x3 neighborhood mean distance & possibility/likelihood factor
        d2_mean = np.stack([uniform_filter((vol_norm - c) ** 2, size=3, mode="nearest") + eps for c in centers], axis=0)
        num_zeta = np.stack([uniform_filter(mu[c] * vol_norm, size=3, mode="nearest") for c in range(n_clusters)], axis=0)
        den_zeta = np.maximum(mean_vol, eps)
        zeta = np.clip(num_zeta / den_zeta[None, ...], eps, 1.0)

        # 3. Local membership update (u) with local fuzzy entropy
        u_mean = np.stack([uniform_filter(u[c], size=3, mode="nearest") for c in range(n_clusters)], axis=0)
        ent_l = np.clip(-np.log(np.clip(u_mean, eps, 1.0)), 0.0, 10.0)
        if mode == "fcmgsle":
            term_l = np.maximum((1.0 - alpha) * (d2_mean / zeta + 0.05 * ent_l), eps)
        else:
            term_l = np.maximum((1.0 - alpha) * m * d2_mean * zeta + 0.05 * ent_l, eps)
        inv_l = term_l ** (-1.0 / (m - 1.0))
        u = inv_l / (np.sum(inv_l, axis=0, keepdims=True) + eps)

        # 4. Update cluster centers
        mu_m = mu ** m
        u_m = u ** m
        w_g = alpha * mu_m
        w_l = (1.0 - alpha) * u_m * (zeta if mode == "fmfcm" else (1.0 / zeta))
        num_c = np.sum(w_g * vol_norm[None, ...] + w_l * mean_vol[None, ...], axis=(1, 2, 3))
        den_c = np.sum(w_g + w_l, axis=(1, 2, 3)) + eps
        centers = num_c / den_c

        if np.max(np.abs(centers - prev_centers)) < tol:
            break

    # Final membership function combining GMF and LMF
    comb = (np.clip(mu, eps, 1.0) ** p) * (np.clip(u, eps, 1.0) ** q)
    final_mf = comb / (np.sum(comb, axis=0, keepdims=True) + eps)
    labels = np.argmax(final_mf, axis=0).astype(np.int64)

    n_vox = float(vol_norm.size)
    vpc = float(np.sum(final_mf ** 2) / n_vox)
    vpe = float(-np.sum(final_mf * np.log(np.clip(final_mf, eps, 1.0))) / n_vox)
    return labels, final_mf.astype(np.float32), vpc, vpe
