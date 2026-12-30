# Modified for GenFusion360. See licenses/DVLT.txt and licenses/DVLT-third-party.md.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional geometric priors for DVLT (camera pose, intrinsics, depth).

Mirrors the HunyuanWorld-Mirror conditioning recipe: every prior is turned
into a scale-free representation before it is embedded, so the model only
receives relative structure and keeps producing its own metric-free output.

* Poses: camera-to-world ``[t | q]`` expressed relative to frame 0, with
  translations normalized into the unit cube per batch element.
* Intrinsics: ``(fx / W, fy / H, cx / W, cy / H)``.
* Depth: per-frame 1 % / 99 % percentile normalization to ``[0, 1]``;
  zero / non-finite entries are treated as holes and stay at zero.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from genfusion360.reconstruction.dvlt.rotation import mat_to_quat


def normalize_pose_translations(extrinsics_c2w: Tensor, padding: float = 0.1) -> Tensor:
    """Map camera centers of each batch element into ``[0, 1]^3``.

    Args:
        extrinsics_c2w: ``(B, S, 4, 4)`` or ``(B, S, 3, 4)`` camera-to-world poses.
        padding: fraction of the unit cube kept free on every side.

    Returns:
        ``(B, S, 3, 4)`` poses with the same rotations and rescaled translations.
    """
    ext = torch.nan_to_num(extrinsics_c2w[..., :3, :4].float(), nan=0.0, posinf=1e6, neginf=-1e6)
    pos = ext[..., :3, 3]  # (B, S, 3)
    S = pos.shape[1]
    if S > 10:
        lo = torch.quantile(pos, 0.05, dim=1)
        hi = torch.quantile(pos, 0.95, dim=1)
    else:
        lo = pos.amin(dim=1)
        hi = pos.amax(dim=1)
    extent = (hi - lo).clamp_min(1e-6).amax(dim=-1, keepdim=True)  # (B, 1) uniform scale
    scale = (extent / (1.0 - 2.0 * padding)).clamp(1e-6, 1e6)
    center = 0.5 * (lo + hi)
    pos_n = ((pos - center[:, None]) / scale[:, None] + 0.5).clamp(0.0, 1.0)
    out = ext.clone()
    out[..., :3, 3] = pos_n
    return out


def canonicalize_to_first_frame(extrinsics_c2w: Tensor) -> Tensor:
    """Express ``(B, S, 4, 4)`` c2w poses relative to frame 0 of each batch element.

    Training batches are already scene-normalized into camera-0's frame
    (``normalize_scene: true``), so this is an identity there; evaluation and
    user-supplied poses live in an arbitrary world frame, and without this the
    pose token would receive rotations in a frame the model never saw.
    """
    ext = extrinsics_c2w.float()
    if ext.shape[-2] == 3:
        bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=ext.device).expand(*ext.shape[:-2], 1, 4)
        ext = torch.cat([ext, bottom], dim=-2)
    first_inv = torch.linalg.inv(ext[:, :1])  # (B, 1, 4, 4)
    return first_inv @ ext


def poses_to_vector(extrinsics_c2w: Tensor, padding: float = 0.1) -> Tensor:
    """``(B, S, 4, 4)`` c2w -> ``(B, S, 7)`` = [t_normalized (3), quat xyzw (4)].

    Poses are first made relative to frame 0 (see
    :func:`canonicalize_to_first_frame`), then translations are normalized.
    """
    ext = normalize_pose_translations(canonicalize_to_first_frame(extrinsics_c2w), padding=padding)
    q = mat_to_quat(ext[..., :3, :3])
    return torch.cat([ext[..., :3, 3], q], dim=-1).float()


def intrinsics_to_vector(intrinsics: Tensor, H: int, W: int) -> Tensor:
    """``(B, S, 3, 3)`` pinhole K -> ``(B, S, 4)`` = (fx/W, fy/H, cx/W, cy/H)."""
    K = intrinsics.float()
    return torch.stack(
        [K[..., 0, 0] / W, K[..., 1, 1] / H, K[..., 0, 2] / W, K[..., 1, 2] / H],
        dim=-1,
    )


def normalize_depth(
    depth: Tensor,
    valid: Optional[Tensor] = None,
    lo_pct: float = 0.01,
    hi_pct: float = 0.99,
    eps: float = 1e-6,
) -> Tensor:
    """Per-frame percentile normalization of a ``(B, S, H, W)`` depth/range map.

    Invalid pixels (``valid`` False, non-finite, or ``<= 0``) are excluded from
    the percentile statistics and returned as exactly ``0``.
    """
    B, S, H, W = depth.shape
    d = torch.nan_to_num(depth.float(), nan=0.0, posinf=0.0, neginf=0.0)
    ok = d > 0
    if valid is not None:
        ok = ok & valid.bool()
    flat = d.reshape(B * S, H * W)
    ok_flat = ok.reshape(B * S, H * W)
    out = torch.zeros_like(flat)
    # Loop per frame: torch.quantile refuses inputs above ~16M elements and
    # every frame has its own valid subset anyway.
    for i in range(B * S):
        vals = flat[i][ok_flat[i]]
        if vals.numel() == 0:
            continue
        if vals.numel() > 100:
            lo = torch.quantile(vals, lo_pct)
            hi = torch.quantile(vals, hi_pct)
        else:
            lo, hi = vals.min(), vals.max()
        if hi <= lo:
            hi = lo + 1.0
        out[i] = ((flat[i] - lo) / (hi - lo + eps)).clamp(0.0, 1.0)
    out = out * ok_flat
    return out.reshape(B, S, H, W)


def augment_depth_prior(
    depth: Tensor,
    valid: Optional[Tensor],
    keep_range: Tuple[float, float] = (0.2, 1.0),
    noise_std: float = 0.05,
    block: int = 14,
) -> Tuple[Tensor, Tensor]:
    """Training-time corruption of a GT depth prior.

    Drops a random fraction of ``block x block`` cells per frame (so the model
    cannot copy a dense GT map) and applies multiplicative Gaussian noise.

    Returns the corrupted depth and the surviving validity mask.
    """
    B, S, H, W = depth.shape
    dev = depth.device
    ok = torch.isfinite(depth) & (depth > 0)
    if valid is not None:
        ok = ok & valid.bool()
    keep = torch.empty(B, S, 1, 1, device=dev).uniform_(keep_range[0], keep_range[1])
    hb, wb = (H + block - 1) // block, (W + block - 1) // block
    cell = torch.rand(B, S, hb, wb, device=dev) < keep
    cell = cell.repeat_interleave(block, dim=2).repeat_interleave(block, dim=3)[..., :H, :W]
    ok = ok & cell
    d = depth.float()
    if noise_std > 0:
        d = d * (1.0 + noise_std * torch.randn_like(d))
    d = torch.where(ok, d, torch.zeros_like(d)).clamp_min(0.0)
    return d, ok
