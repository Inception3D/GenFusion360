# Modified for GenFusion360. See licenses/.
"""Per-pixel Plucker ray maps for pinhole and equirectangular frames, and the
source-anchored camera normalisation.

OpenCV camera frame
(x right, y down, z forward); an ERP frame's column 0 is longitude -pi, row 0
is latitude +pi/2, and the centre column looks down +z. A ray map is
``[d | o x d]`` per pixel, pixel-unshuffled by the VAE stride so one 8x8 pixel
block of rays becomes 384 channels of one latent cell, exactly as VGGT-Diff
feeds its Plucker condition.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def erp_unit_rays(height: int, width: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """``[H, W, 3]`` unit rays of an equirectangular frame in the camera frame."""
    y = torch.arange(height, device=device, dtype=dtype)
    x = torch.arange(width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    lon = 2.0 * math.pi * ((xx + 0.5) / width - 0.5)
    lat = math.pi * (0.5 - (yy + 0.5) / height)
    cos_lat = torch.cos(lat)
    return torch.stack([cos_lat * torch.sin(lon), -torch.sin(lat), cos_lat * torch.cos(lon)], dim=-1)


def pinhole_unit_rays(intrinsics: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """``[F, H, W, 3]`` unit rays through pixel centres for ``[F, 3, 3]`` intrinsics."""
    device, dtype = intrinsics.device, intrinsics.dtype
    y = torch.arange(height, device=device, dtype=dtype)
    x = torch.arange(width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    pixels = torch.stack([xx + 0.5, yy + 0.5, torch.ones_like(xx)], dim=-1)  # [H, W, 3]
    inv_k = torch.linalg.inv(intrinsics)  # [F, 3, 3]
    rays = torch.einsum("fij,hwj->fhwi", inv_k, pixels)
    return F.normalize(rays, dim=-1)


def plucker_rays(c2w: torch.Tensor, rays_cam: torch.Tensor) -> torch.Tensor:
    """``[F, 6, H, W]`` Plucker coordinates from ``[F, 4, 4]`` poses and ``[F, H, W, 3]`` camera rays."""
    rotation = c2w[:, :3, :3]
    origin = c2w[:, :3, 3]
    direction = F.normalize(torch.einsum("fij,fhwj->fhwi", rotation, rays_cam), dim=-1)
    origin = origin[:, None, None, :].expand_as(direction)
    moment = torch.cross(origin, direction, dim=-1)
    return torch.cat([direction, moment], dim=-1).permute(0, 3, 1, 2).contiguous()


def frame_raymaps(
    c2w: torch.Tensor, intrinsics: torch.Tensor, is_erp: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """``[F, 6, H, W]``: ERP frames use the equirectangular ray grid, the rest their intrinsics."""
    rays = pinhole_unit_rays(intrinsics, height, width)
    erp = erp_unit_rays(height, width, device=c2w.device, dtype=c2w.dtype)[None].expand_as(rays)
    rays = torch.where(is_erp.view(-1, 1, 1, 1), erp, rays)
    return plucker_rays(c2w, rays)


def packed_raymaps(c2w, intrinsics, is_erp, height, width, *, ray_stride=1):
    """Group each 8x8 block of rays into the 384 channels of one Wan latent cell."""
    if ray_stride != 1:
        # Wan2.2 covers 16x16 pixels per cell with the same 8x8 ray samples.
        intrinsics = intrinsics.clone()
        intrinsics[:, :2] /= ray_stride
        height, width = height // ray_stride, width // ray_stride
    maps = frame_raymaps(c2w, intrinsics, is_erp, height, width)
    return F.pixel_unshuffle(maps, 8).permute(1, 0, 2, 3).contiguous()


def normalize_cameras_np(c2w, is_source, trajectory=False):
    """Anchor at the source nearest the source centroid. Preserve trajectory units.

    Multi-view scenes use the mean source baseline. For a single source we
    use the target baselines to define scale, as in training.
    """
    eps = 1e-6
    c2w = np.asarray(c2w, dtype=np.float64)
    sources = np.flatnonzero(is_source)
    centres = c2w[sources, :3, 3]
    anchor = sources[np.argmin(np.linalg.norm(centres - centres.mean(axis=0), axis=1))]
    rot_a = c2w[anchor, :3, :3]
    t_a = c2w[anchor, :3, 3]
    rotation = np.einsum("ij,fjk->fik", rot_a.T, c2w[:, :3, :3])
    translation = (c2w[:, :3, 3] - t_a) @ rot_a
    distance = np.linalg.norm(translation, axis=1)
    others = np.arange(len(c2w)) != anchor
    other_sources = is_source & others
    if trajectory:
        scale = 1.0
    elif other_sources.any() and distance[other_sources].mean() > eps:
        scale = float(distance[other_sources].mean())
    else:
        scale = max(float(distance[others].mean()), eps)
    translation = translation / scale
    out = np.tile(np.eye(4, dtype=np.float64), (len(c2w), 1, 1))
    out[:, :3, :3] = rotation
    out[:, :3, 3] = translation
    return out.astype(np.float32), scale
