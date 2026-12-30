# Modified for GenFusion360. See licenses/.
"""Equirectangular projection and cubemap sampling for panoramic supervision.

Conventions for a full equirectangular image:
    Camera frame: x = right, y = down, z = forward (OpenCV).

Equirect pixel grid (iy = row, ix = column) -> spherical:
    yaw   = (iy / H - 0.5) * pi          # in [-pi/2, pi/2], iy=0 at top
    pitch = (ix / W - 0.5) * 2 * pi      # in [-pi, pi], ix=W/2 image center
    x = cos(yaw) * sin(pitch)            # +X right
    y = sin(yaw)                         # +Y down
    z = cos(yaw) * cos(pitch)            # +Z forward (image center)

dist (along-ray distance, what Realsee/Gibson/2D-3D-S depth files store) is
related to the cartesian point cloud by ``pts_cam = dist * ray_eq``.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch


def equirect_ray_grid_torch(height: int, width: int, device, dtype):
    """Return an [H,W,3] unit ray grid in OpenCV camera coordinates."""
    import torch as _torch

    iy = _torch.arange(height, device=device, dtype=_torch.float32) + 0.5
    ix = _torch.arange(width, device=device, dtype=_torch.float32) + 0.5
    yaw = (iy / float(height) - 0.5) * math.pi
    pitch = (ix / float(width) - 0.5) * 2.0 * math.pi
    cy = _torch.cos(yaw)
    sy = _torch.sin(yaw)
    cp = _torch.cos(pitch)
    sp = _torch.sin(pitch)
    x = cy[:, None] * sp[None, :]
    y = sy[:, None].expand(height, width)
    z = cy[:, None] * cp[None, :]
    rays = _torch.stack([x, y, z], dim=-1)
    return rays.to(dtype)


def equirect_to_face_grids(
    face_size: int, device, fov_deg: float = 90.0, face_names: Optional[Tuple[str, ...]] = None
):
    """For each face pixel, the equirect grid_sample coordinate that pixel
    samples from. Used to cut a GT equirect tensor into 6 perspective faces
    that align with the face-tile renderer's render-side face cameras.

    The mapping is independent of ``pano_h`` / ``pano_w`` (the sampling is in
    normalized [-1, 1] grid_sample coords), so a single precompute serves any
    equirect resolution.

    Args:
        face_size: target perspective face height = width, in pixels.
        device: torch device for the returned grids.
        fov_deg: face FOV (default 90 -> fx = fy = face_size / 2).
        face_names: subset of ``CUBE_FACE_NAMES`` to compute (default all 6).

    Returns:
        dict[face_name -> [1, face_size, face_size, 2]] grid_sample coords.
        Use with ``F.grid_sample(equirect[None], grid, padding_mode='border',
        align_corners=False)``.
    """
    import torch as _torch

    from genfusion360.reconstruction.cubemap import (
        CUBE_FACE_NAMES,
        cube_face_local_rotations,
    )

    if face_names is None:
        face_names = CUBE_FACE_NAMES

    F = int(face_size)
    fx = fy = F / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    cx = cy = F / 2.0
    u = _torch.arange(F, device=device, dtype=_torch.float32) + 0.5
    v = _torch.arange(F, device=device, dtype=_torch.float32) + 0.5
    uu, vv = _torch.meshgrid(u, v, indexing="xy")
    x_face = (uu - cx) / fx
    y_face = (vv - cy) / fy
    z_face = _torch.ones_like(x_face)
    rays_face = _torch.stack([x_face, y_face, z_face], dim=-1)  # [F, F, 3]
    rays_face = rays_face / rays_face.norm(dim=-1, keepdim=True)

    R_face_locals = cube_face_local_rotations()
    grids = {}
    for name in face_names:
        R = _torch.from_numpy(R_face_locals[name]).to(device).float()  # face->pano
        rays_pano = _torch.einsum("ij,fgj->fgi", R, rays_face)  # [F, F, 3]
        # Spherical (yaw, pitch) in pano frame.
        yaw = _torch.asin(rays_pano[..., 1].clamp(-1.0, 1.0))
        pitch = _torch.atan2(rays_pano[..., 0], rays_pano[..., 2])
        # Normalized equirect grid_sample coords (align_corners=False):
        #   ix/W = pitch/(2pi) + 0.5  -> grid_x = pitch / pi
        #   iy/H = yaw/pi   + 0.5     -> grid_y = 2 * yaw / pi
        grid_x = pitch / math.pi
        grid_y = 2.0 * yaw / math.pi
        grids[name] = _torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    return grids


def equirect_to_faces(
    equirect: "torch.Tensor",
    face_size: int,
    fov_deg: float = 90.0,
    mode: str = "bilinear",
    face_names: Optional[Tuple[str, ...]] = None,
):
    """Cut an equirect tensor into 6 perspective face tensors.

    Args:
        equirect: ``[..., C, H, W]`` torch tensor. Any leading batch / view
            dims are flattened, sampled, then restored.
        face_size: target face side length in pixels.
        fov_deg: face FOV (default 90).
        mode: grid_sample interpolation mode.
        face_names: subset of CUBE_FACE_NAMES (default all 6).

    Returns:
        ``[..., 6, C, face_size, face_size]`` tensor (faces along a new dim
        right before the channel dim), ordered by ``face_names``.

    Notes:
        Uses ``padding_mode='border'`` -- the wrap-around column at pitch=±pi
        is handled at sub-pixel accuracy by padding the equirect with one
        extra column copied from the leftmost column before sampling. This
        prevents seam artifacts at the back face.
    """
    import torch as _torch
    import torch.nn.functional as _Fn

    from genfusion360.reconstruction.cubemap import CUBE_FACE_NAMES

    if face_names is None:
        face_names = CUBE_FACE_NAMES

    *lead, C, H, W = equirect.shape
    Btot = 1
    for s in lead:
        Btot *= s
    flat = equirect.reshape(Btot, C, H, W)

    # Wrap-around: pad one column on the right copied from the leftmost
    # column so bilinear sampling at pitch=+pi blends cleanly.
    flat = _torch.cat([flat, flat[:, :, :, :1]], dim=-1)  # [Btot, C, H, W+1]
    # The grid was built assuming width W, so rescale grid_x so the +1 wrap
    # column lands at the right place. With align_corners=False the
    # normalized coord 1.0 maps to pixel index W (in a W+1-pixel image).
    # Scale factor: x_old_norm in [-1, 1] for W pixels -> x_new_norm = x_old * W / (W + 1).
    scale_x = float(W) / float(W + 1)

    grids = equirect_to_face_grids(face_size, equirect.device, fov_deg, face_names)
    out_faces = []
    for name in face_names:
        g = grids[name].clone()
        g[..., 0] = g[..., 0] * scale_x
        g = g.expand(Btot, -1, -1, -1)
        sampled = _Fn.grid_sample(flat.float(), g, mode=mode, padding_mode="border", align_corners=False).to(
            equirect.dtype
        )
        out_faces.append(sampled)

    # Stack faces -> [Btot, 6, C, F, F] -> restore leading dims.
    stacked = _torch.stack(out_faces, dim=1)
    return stacked.reshape(*lead, len(face_names), C, face_size, face_size)


def cube_to_equirect_grids(pano_h: int, pano_w: int, device, face_names: Optional[Tuple[str, ...]] = None):
    """Pre-compute the equirect -> per-face sampling grids for `cube_faces_to_equirect`.

    Each equirect pixel is assigned to the cube face whose camera +Z is closest
    to that pixel's pano-frame ray direction; within that face, a grid_sample
    coordinate in image space ([-1, 1]) is computed by perspective projection.

    Returns:
        face_idx : [pano_h, pano_w] long tensor of face index 0..5
            (order = face_names, default = CUBE_FACE_NAMES).
        grids    : dict[name -> [1, pano_h, pano_w, 2]] grid_sample coordinates
            in normalized face image space.
    """
    import torch as _torch  # local alias to keep numpy import path lazy if torch missing

    from genfusion360.reconstruction.cubemap import (
        CUBE_FACE_NAMES,
        cube_face_local_rotations,
    )

    if face_names is None:
        face_names = CUBE_FACE_NAMES

    ys = _torch.arange(pano_h, device=device, dtype=_torch.float32) + 0.5
    xs = _torch.arange(pano_w, device=device, dtype=_torch.float32) + 0.5
    yy, xx = _torch.meshgrid(ys, xs, indexing="ij")
    yaw = (yy / pano_h - 0.5) * math.pi
    pitch = (xx / pano_w - 0.5) * 2.0 * math.pi
    dx = _torch.cos(yaw) * _torch.sin(pitch)
    dy = _torch.sin(yaw)
    dz = _torch.cos(yaw) * _torch.cos(pitch)
    dirs = _torch.stack([dx, dy, dz], dim=-1)  # [H, W, 3]

    R_face_locals = cube_face_local_rotations()
    z_scores = []
    grids = {}
    for name in face_names:
        R = _torch.from_numpy(R_face_locals[name]).to(device).float()
        d_face = _torch.einsum("ji,hwj->hwi", R, dirs)  # pano -> face cam frame
        z_scores.append(d_face[..., 2])
        denom = _torch.clamp(d_face[..., 2], min=1e-6)
        gx = d_face[..., 0] / denom
        gy = d_face[..., 1] / denom
        grids[name] = _torch.stack([gx, gy], dim=-1).unsqueeze(0)
    face_idx = _torch.argmax(_torch.stack(z_scores, dim=0), dim=0)
    return face_idx, grids


def cube_faces_to_equirect(
    faces, pano_h: int, pano_w: int, face_names: Optional[Tuple[str, ...]] = None, mode: str = "bilinear"
):
    """Stitch 6 face tensors into an equirect tensor.

    Args:
        faces : either a dict[name -> [C, Hf, Wf]] tensor, or a tensor of shape
            [6, C, Hf, Wf] in the order specified by ``face_names``.
        pano_h, pano_w : output equirect resolution. Must satisfy ``pano_w ==
            2 * pano_h`` for the standard equirect aspect.
        face_names : ordering of faces. Default ``CUBE_FACE_NAMES`` (front,
            right, back, left, up, down).

    Returns:
        ``[C, pano_h, pano_w]`` equirect tensor on the same device as inputs.
    """
    import torch as _torch
    import torch.nn.functional as F

    from genfusion360.reconstruction.cubemap import CUBE_FACE_NAMES

    if face_names is None:
        face_names = CUBE_FACE_NAMES

    if isinstance(faces, dict):
        face_dict = {n: faces[n] for n in face_names}
    else:
        face_dict = {n: faces[i] for i, n in enumerate(face_names)}

    sample = next(iter(face_dict.values()))
    device = sample.device
    C = sample.shape[0]

    face_idx, grids = cube_to_equirect_grids(pano_h, pano_w, device, face_names=face_names)
    out = _torch.zeros(C, pano_h, pano_w, device=device, dtype=sample.dtype)
    for i, name in enumerate(face_names):
        f = face_dict[name].to(device).unsqueeze(0)  # [1, C, Hf, Wf]
        sampled = F.grid_sample(
            f.float(),
            grids[name].to(f.device),
            mode=mode,
            padding_mode="border",
            align_corners=False,
        )[0].to(out.dtype)
        mask = face_idx == i
        out[:, mask] = sampled[:, mask]
    return out
