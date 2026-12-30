# Modified for GenFusion360. See licenses/DVLT.txt and licenses/DVLT-third-party.md.
# SPDX-FileCopyrightText: Copyright (c) Microsoft Corporation
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# :func:`create_uv_grid` is a port of MoGe's ``normalized_view_plane_uv``:
#   https://github.com/microsoft/MoGe/blob/main/moge/utils/geometry_torch.py
# Original work licensed under the MIT License:
#   https://opensource.org/licenses/MIT

"""Utility helpers for decoder heads.

Currently provides:

* :func:`create_uv_grid` — normalized UV coordinate grid (MoGe convention).
* :func:`extri_intri_to_pose_enc` / :func:`pose_enc_to_extri_intri` — pack and
  unpack camera extrinsics + intrinsics into a compact 9-channel encoding
  (translation 3 + quaternion 4 + vertical/horizontal field of view 2).
"""

from typing import Optional, Tuple

import torch
from torch import Tensor

from genfusion360.reconstruction.dvlt.rotation import mat_to_quat


def create_uv_grid(
    width: int,
    height: int,
    aspect_ratio: Optional[float] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create a normalized UV grid of shape ``(width, height, 2)``.

    Top-left corner sits at ``(-aspect / diag, -1 / diag)`` and bottom-right
    at ``(aspect / diag, 1 / diag)`` where ``diag = sqrt(1 + aspect ** 2)``,
    matching MoGe's ``normalized_view_plane_uv`` convention.
    """
    if aspect_ratio is None:
        aspect_ratio = width / height

    span_x = aspect_ratio / (1 + aspect_ratio**2) ** 0.5
    span_y = 1 / (1 + aspect_ratio**2) ** 0.5

    u = torch.linspace(
        -span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype, device=device
    )
    v = torch.linspace(
        -span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype, device=device
    )
    u, v = torch.meshgrid(u, v, indexing="xy")
    uv = torch.stack([u, v], dim=-1)
    return uv


# -----------------------------------------------------------------------------
# Camera pose encoding.
#
# Channel layout: ``[Tx, Ty, Tz, qx, qy, qz, qw, fov_h, fov_w]`` with the
# principal point fixed at the image centre. Single-encoding, parameter-free.
# -----------------------------------------------------------------------------


def extri_intri_to_pose_enc(
    extrinsics: Tensor,
    intrinsics: Optional[Tensor] = None,
    image_size_hw: Optional[Tuple[int, int]] = None,
) -> Tensor:
    """Pack extrinsics (and optionally intrinsics) into a compact pose encoding.

    Output layout:

    * 7-channel when ``intrinsics is None``: ``[T (3) | quat_xyzw (4)]``.
    * 9-channel otherwise: append ``[fov_h, fov_w]`` computed under the
      assumption of a centred principal point,
      ``fov_axis = 2 * atan((side_pixels / 2) / focal_axis)`` with ``fov_h``
      from image height and ``fy``, and ``fov_w`` from image width and ``fx``.

    Args:
        extrinsics: ``(..., 3, 4)`` ``[R | t]``; agnostic to whether ``R`` is
            camera-to-world or world-to-camera.
        intrinsics: optional ``(..., 3, 3)`` with ``fx`` at ``[..., 0, 0]`` and
            ``fy`` at ``[..., 1, 1]``.
        image_size_hw: ``(H, W)`` in pixels; required when ``intrinsics`` is
            provided.

    Returns:
        ``(..., 7)`` if ``intrinsics is None`` else ``(..., 9)``.
    """
    rotation = extrinsics[..., :3, :3]
    translation = extrinsics[..., :3, 3]
    quat_xyzw = mat_to_quat(rotation)

    components = [translation, quat_xyzw]

    if intrinsics is not None:
        if image_size_hw is None:
            raise ValueError("image_size_hw is required when intrinsics is provided")
        height, width = image_size_hw
        half_h = 0.5 * height
        half_w = 0.5 * width
        fov_h = 2.0 * torch.atan(half_h / intrinsics[..., 1, 1])
        fov_w = 2.0 * torch.atan(half_w / intrinsics[..., 0, 0])
        components.extend([fov_h.unsqueeze(-1), fov_w.unsqueeze(-1)])

    return torch.cat(components, dim=-1).float()
