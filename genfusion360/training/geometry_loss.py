# Modified for GenFusion360. See licenses/.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in
# licenses/dvlt/VGGT-LICENSE.txt in the root of this source tree.
#
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Ray supervision and normalization adapted from DVLT.
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# The DVLT contributions are licensed under Apache-2.0.
"""Scale-normalized geometry supervision for pinhole and equirectangular images."""

import torch
import torch.nn.functional as F
from torch import nn

from genfusion360.reconstruction.dvlt.pose_encoding import extri_intri_to_pose_enc


def bounded(x):
    """Limit extreme residuals, including the summed edge residual before division."""
    return torch.where(torch.isfinite(x), x, 0.0).clamp(-100, 100)


def normalization(points, mask, area):
    distances = points.norm(dim=-1)
    weight = mask.to(distances) * area.to(distances)
    scale = (distances * weight).sum((1, 2, 3)) / (weight.sum((1, 2, 3)) + 1e-3)
    return scale.clamp(1e-3, 1e3)[:, None, None, None, None]


def weighted_mean(x, mask, area):
    weight = mask.to(x) * area.to(x)
    return (x * weight).flatten(1).sum(1) / weight.flatten(1).sum(1).clamp_min(1e-8)


def edge_loss(prediction, target, mask, weights, wrap):
    """Return the weighted difference in adjacent depths, including each ERP seam."""
    mask = mask[..., None].expand(-1, -1, -1, prediction.shape[-1])

    weights = weights[..., None].expand_as(mask)

    pred_masked = torch.mul(mask, prediction)
    gt_masked = torch.mul(mask, target)

    # x-gradients
    grad_x_pred = pred_masked[:, :, 1:] - pred_masked[:, :, :-1]
    grad_x_gt = gt_masked[:, :, 1:] - gt_masked[:, :, :-1]

    # y-gradients
    grad_y_pred = pred_masked[:, 1:, :] - pred_masked[:, :-1, :]
    grad_y_gt = gt_masked[:, 1:, :] - gt_masked[:, :-1, :]

    # |∇D - ∇D_hat| with masking
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x_diff = torch.abs(grad_x_pred - grad_x_gt)
    grad_x_diff = torch.mul(mask_x, grad_x_diff)

    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y_diff = torch.abs(grad_y_pred - grad_y_gt)
    grad_y_diff = torch.mul(mask_y, grad_y_diff)

    weight_x = 0.5 * (weights[:, :, 1:] + weights[:, :, :-1])
    weight_y = 0.5 * (weights[:, 1:, :] + weights[:, :-1, :])
    grad_x_diff = grad_x_diff * weight_x
    grad_y_diff = grad_y_diff * weight_y

    wrap_diff = prediction.new_zeros(prediction.shape[0])
    wrap_divisor = prediction.new_zeros(prediction.shape[0])
    if wrap.any():
        wrap_mask = mask[:, :, -1] * mask[:, :, 0]
        pred_wrap = prediction[:, :, 0] - prediction[:, :, -1]
        gt_wrap = target[:, :, 0] - target[:, :, -1]
        wrap_map = (pred_wrap - gt_wrap).abs() * wrap_mask
        wrap_weight = 0.5 * (weights[:, :, -1] + weights[:, :, 0])
        wrap_map = wrap_map * wrap_weight
        wrap_factor = wrap.to(prediction.dtype)
        wrap_diff = wrap_map.sum(dim=(1, 2)) * wrap_factor
        wrap_divisor = (wrap_mask * wrap_weight).sum(dim=(1, 2)) * wrap_factor

    divisor_per_sample = (
        (mask_x * weight_x).sum(dim=(1, 2, 3)) + (mask_y * weight_y).sum(dim=(1, 2, 3)) + wrap_divisor
    ).clamp(min=1e-8)

    # Per-sample loss: sum over spatial dims, normalize by per-sample divisor
    edge_loss = torch.sum(grad_x_diff, (1, 2, 3)) + torch.sum(grad_y_diff, (1, 2, 3)) + wrap_diff
    # Apply check_and_fix_inf_nan BEFORE division to match original behavior (clamps raw values)
    edge_loss = bounded(edge_loss)
    edge_loss = edge_loss / divisor_per_sample  # (N,)
    return edge_loss


def multiscale_edges(pred, gt, mask, area, erp):
    b, s, h, w, _ = pred.shape
    total = pred.new_zeros(b * s)
    pred, gt = pred.flatten(0, 1), gt.flatten(0, 1)
    area = area.expand(b, s, h, w).flatten(0, 1)
    mask = mask.flatten(0, 1)
    for stride in (1, 2, 4, 8):
        idx = (slice(None), slice(None, None, stride), slice(None, None, stride))
        total = total + edge_loss(pred[idx], gt[idx], mask[idx], area[idx], erp.flatten())
    return (total / 4).view(b, s).mean(1)


def ray_loss(pred, gt, pred_scale, gt_scale, mask, area):
    valid = mask & (mask.sum((-1, -2)) > 100)[..., None, None]
    pred_dir = F.normalize(pred[..., :3].float(), dim=-1)
    gt_dir = F.normalize(gt[..., :3].float(), dim=-1)
    direction = 1.0 - (pred_dir * gt_dir).sum(-1).clamp(-1.0, 1.0)
    origin = (pred[..., 3:] / pred_scale - gt[..., 3:] / gt_scale).abs().mean(-1)
    return weighted_mean(bounded(direction), valid, area) + weighted_mean(bounded(origin), valid, area)


def camera_loss(pred, batch, pred_scale, gt_scale, mask, erp):
    """Use translation, quaternion and pinhole field of view from the camera head."""
    intr = batch["intrinsics"]
    k = torch.where(erp[..., None, None], torch.eye(3, device=intr.device, dtype=intr.dtype), intr)
    gt = extri_intri_to_pose_enc(batch["extrinsics_c2w"], k, batch["images"].shape[-2:])
    translation = pred[..., :3] / pred_scale.view(-1, 1, 1) - gt[..., :3] / gt_scale.view(-1, 1, 1)
    loss_t = bounded(translation.abs()).flatten(1).mean(1)
    loss_r = bounded((pred[..., 3:7] - gt[..., 3:7]).abs()).flatten(1).mean(1)
    fov = bounded((pred[..., 7:] - gt[..., 7:]).abs()).mean(-1)
    loss_fov = (fov * ~erp).sum(1) / (~erp).sum(1).clamp_min(1)
    return (loss_t + loss_r + 0.5 * loss_fov) * (mask[:, 0].sum((-1, -2)) > 100)


class GeometryLoss(nn.Module):
    """Regress world points and ranges directly. Apply the edge term only to synthetic ranges."""

    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def forward(self, pred, batch):
        valid, area = batch["point_masks"], batch["pixel_weights"]
        erp = batch["camera_model"] == 2
        ps = normalization(pred["world_points"], valid, area)
        gs = normalization(batch["world_points"], valid, area)
        gt_points = bounded(batch["world_points"]) / gs
        pred_points = pred["world_points"] / ps
        gt_range = bounded(batch["depths"])[..., None] / gs
        pred_range = pred["depth"] / ps
        synthetic = valid & batch["is_synthetic"][..., None, None]
        edges = multiscale_edges(pred_range, gt_range, synthetic, area, erp)
        terms = {
            "pmap": weighted_mean(bounded(torch.norm(gt_points - pred_points, dim=-1)), valid, area),
            "range": weighted_mean(bounded(torch.norm(gt_range - pred_range, dim=-1)), valid, area) + edges,
            "ray": ray_loss(pred["rays"], batch["world_rays"], ps, gs, valid, area),
            "cam": camera_loss(pred["pose_enc"], batch, ps, gs, valid, erp),
        }
        total = sum((v * self.weights[name]).mean() for name, v in terms.items())
        return total, {f"loss_{k}": v.detach().mean() for k, v in terms.items()}
