# Modified for GenFusion360. See licenses/DVLT.txt and licenses/DVLT-third-party.md.
# SPDX-FileCopyrightText: Copyright (c) Microsoft Corporation.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# ResidualConvBlock and DecoderHead (conv mode) are adapted from MoGe
# (https://github.com/microsoft/MoGe), distributed by Microsoft under the MIT
# License. See licenses/DVLT-third-party.md for the full license text.

"""Decoder heads for the DVLT model: spatial dense heads and camera head."""

from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from genfusion360.reconstruction.dvlt import Block, create_uv_grid
from genfusion360.reconstruction.dvlt.constants import CameraModel
from genfusion360.reconstruction.dvlt.rays import equirectangular_camera_unit_rays


def _concat_projection_coords(x: Tensor, aspect_ratio: float, camera_model: Tensor) -> Tensor:
    """Append periodic ERP directions or homogeneous perspective UV coords."""
    h, w = x.shape[-2:]
    uv = create_uv_grid(w, h, aspect_ratio=aspect_ratio, dtype=x.dtype, device=x.device)
    perspective = torch.cat([uv, torch.ones_like(uv[..., :1])], dim=-1)
    erp = equirectangular_camera_unit_rays(h, w, device=x.device, dtype=x.dtype)
    mask = (camera_model.reshape(-1) == CameraModel.EQUIRECTANGULAR.value).view(-1, 1, 1, 1)
    coords = torch.where(mask, erp.unsqueeze(0), perspective.unsqueeze(0))
    return torch.cat([x, coords.permute(0, 3, 1, 2)], dim=1)


class ProjectionConv2d(nn.Conv2d):
    """3x3 convolution with ERP-horizontal circular or planar replicate pad."""

    def __init__(self, *args, **kwargs):
        kwargs["padding"] = 0
        kwargs.pop("padding_mode", None)
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor, *, is_erp: bool = False) -> Tensor:
        pad_h = self.kernel_size[0] // 2
        pad_w = self.kernel_size[1] // 2
        if is_erp:
            x = F.pad(x, (pad_w, pad_w, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, pad_h, pad_h), mode="replicate")
        else:
            x = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
        return F.conv2d(x, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


class ProjectionSequential(nn.Sequential):
    """Sequential preserving pretrained state-dict keys while forwarding pad mode."""

    def forward(self, x: Tensor, *, is_erp: bool = False) -> Tensor:
        for module in self:
            if isinstance(module, (ProjectionConv2d, ResidualConvBlock, ProjectionSequential)):
                x = module(x, is_erp=is_erp)
            else:
                x = module(x)
        return x


class ResidualConvBlock(nn.Module):
    """Pre-norm residual conv block with GroupNorm and replicate padding.

    Architecture adapted from MoGe (https://github.com/microsoft/MoGe),
    distributed by Microsoft under the MIT License.
    """

    def __init__(self, channels: int, hidden_channels: int = None):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = channels
        self.layers = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.ReLU(inplace=True),
            ProjectionConv2d(channels, hidden_channels, 3),
            nn.GroupNorm(max(1, hidden_channels // 32), hidden_channels),
            nn.ReLU(inplace=True),
            ProjectionConv2d(hidden_channels, channels, 3),
        )

    def forward(self, x, *, is_erp: bool = False):
        residual = x
        for layer in self.layers:
            x = layer(x, is_erp=is_erp) if isinstance(layer, ProjectionConv2d) else layer(x)
        return residual + x


class DecoderHead(nn.Module):
    """Transformer decoder with configurable spatial output.

    Shared front-end: proj_in → transformer blocks → LayerNorm.
    The two output modes are selected by ``head_type``.

      "linear" — per-patch linear projection + pixel_shuffle.
      "conv"   — Progressive ConvTranspose2d upsampling with UV positional
                 encoding, adapted from MoGe's ``ConvStack`` decoder
                 (https://github.com/microsoft/MoGe, MIT License).
    """

    def __init__(
        self,
        in_dim,
        out_dim,
        embed_dim=384,
        depth=2,
        num_heads=6,
        patch_size=14,
        mlp_ratio=4.0,
        rope=None,
        head_type="linear",
        dim_upsample=(256, 128, 64),
        num_res_blocks=2,
        hidden_dim_multiplier=2,
        last_conv_channels=32,
        init_values: Optional[float] = None,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.head_type = head_type
        self.init_values = init_values

        # ---- shared transformer front-end ----
        self.proj_in = nn.Linear(in_dim, embed_dim)
        norm_layer = partial(nn.LayerNorm, eps=1e-5)
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=init_values,
                    norm_layer=norm_layer,
                    qk_norm=True,
                    rope=rope,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)

        # ---- output stage ----
        if head_type == "conv":
            dim_upsample = list(dim_upsample)

            in_channels = [embed_dim] + dim_upsample[:-1]
            self.upsample_blocks = nn.ModuleList()
            for in_ch, out_ch in zip(in_channels, dim_upsample, strict=False):
                block = nn.ModuleList([self._make_upsampler(in_ch + 3, out_ch)])
                for _ in range(num_res_blocks):
                    block.append(ResidualConvBlock(out_ch, hidden_dim_multiplier * out_ch))
                self.upsample_blocks.append(block)

            self.output_block = ProjectionSequential(
                ProjectionConv2d(dim_upsample[-1] + 3, last_conv_channels, 3),
                nn.ReLU(inplace=True),
                nn.Conv2d(last_conv_channels, out_dim, 1),
            )
        else:
            self.head = nn.Linear(embed_dim, out_dim * patch_size * patch_size)

        nn.init.xavier_uniform_(self.proj_in.weight)
        nn.init.zeros_(self.proj_in.bias)

    # F.pad (replicate / circular), the bilinear-upsample backward and cuDNN
    # index with 32 bits, so a single full-resolution activation must stay
    # below 2**31 elements; a token-bound batch of a few hundred small-aspect
    # pinhole frames exceeds that.
    _max_chunk_numel = 2**31 - 1

    def _full_res_chunk(
        self, x: Tensor, H: int, W: int, aspect_ratio: float, camera_model: Tensor, is_erp: bool
    ) -> Tensor:
        x = F.interpolate(x, (H, W), mode="bilinear", align_corners=False)
        x = _concat_projection_coords(x, aspect_ratio, camera_model)
        with torch.amp.autocast("cuda", enabled=False):
            return self.output_block(x.float(), is_erp=is_erp)

    def _full_res_chunked(
        self, x: Tensor, H: int, W: int, aspect_ratio: float, camera_model: Tensor, is_erp: bool
    ) -> Tensor:
        """Upsample to full resolution and run the output block, split over frames when one call would overflow."""
        n, c = x.shape[:2]
        widest = max(c + 3, self.output_block[0].out_channels)
        step = max(1, self._max_chunk_numel // (widest * (H + 2) * (W + 2)))
        if n <= step:
            return self._full_res_chunk(x, H, W, aspect_ratio, camera_model, is_erp)
        return torch.cat(
            [
                self._full_res_chunk(x[i : i + step], H, W, aspect_ratio, camera_model[i : i + step], is_erp)
                for i in range(0, n, step)
            ]
        )

    @staticmethod
    def _make_upsampler(in_channels: int, out_channels: int) -> ProjectionSequential:
        up = ProjectionSequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            ProjectionConv2d(out_channels, out_channels, 3),
        )
        up[0].weight.data[:] = up[0].weight.data[:, :, :1, :1]
        return up

    def forward(self, x, H, W, patch_start_idx=0, pos=None, camera_model=None):
        B = x.shape[0]
        ph, pw = H // self.patch_size, W // self.patch_size

        x = self.proj_in(x)
        for blk in self.blocks:
            x = blk(x, pos=pos)
        features = x
        x = self.norm(x)[:, patch_start_idx:]

        if self.head_type == "conv":
            if camera_model is None:
                camera_model = torch.full((B,), CameraModel.PINHOLE.value, device=x.device, dtype=torch.long)
            camera_model = camera_model.reshape(-1)
            unique_models = torch.unique(camera_model)
            if unique_models.numel() != 1:
                raise ValueError("Conv decoder requires a projection-homogeneous chunk")
            is_erp = int(unique_models.item()) == CameraModel.EQUIRECTANGULAR.value
            aspect_ratio = W / H
            x = x.permute(0, 2, 1).reshape(B, -1, ph, pw)
            for block in self.upsample_blocks:
                x = _concat_projection_coords(x, aspect_ratio, camera_model)
                for layer in block:
                    x = layer(x, is_erp=is_erp)
            x = self._full_res_chunked(x, H, W, aspect_ratio, camera_model, is_erp)
        else:
            with torch.amp.autocast("cuda", enabled=False):
                x = self.head(x.float())
                x = x.transpose(-1, -2).view(B, -1, ph, pw)
                x = F.pixel_shuffle(x, self.patch_size)

        return x, features


class SimpleCameraHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, pose_dim=9):
        super().__init__()
        self.pose_dim = pose_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_pose = nn.Linear(hidden_dim, pose_dim)

    def forward(self, cls_token, B, S):
        x = self.mlp(cls_token)
        with torch.amp.autocast("cuda", enabled=False):
            pose = self.fc_pose(x.float())
            pose[:, 7:] = F.relu(pose[:, 7:])
        return pose.view(B, S, self.pose_dim)
