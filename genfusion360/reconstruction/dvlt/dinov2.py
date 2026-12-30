# Modified for GenFusion360. See licenses/DVLT.txt and licenses/DVLT-third-party.md.
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# DINOv2 vision-transformer backbone. Originally from DINOv2
# distributed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0).
#
# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py
#
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .layers.block import Block


class PatchEmbed(nn.Module):
    def __init__(self, patch_size, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class DINOv2(nn.Module):
    """ViT-B/14 with four register tokens, loaded from the geometry checkpoint."""

    def __init__(self, patch_size=14, num_register_tokens=4):
        super().__init__()
        dim = 768
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.patch_embed = PatchEmbed(patch_size, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37**2, dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, dim))
        self.blocks = nn.ModuleList(
            [Block(dim, 12, init_values=1.0, norm_layer=partial(nn.LayerNorm, eps=1e-6)) for _ in range(12)]
        )
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        # Keep the frozen DINO mask token for strict checkpoint loading.
        self.mask_token = nn.Parameter(torch.zeros(1, dim), requires_grad=False)
        self.use_checkpoint = False

    def interpolate_pos_encoding(self, x, h, w):
        grid = (h // self.patch_size, w // self.patch_size)
        if grid == (37, 37):
            return self.pos_embed
        pos = self.pos_embed.float()
        patches = pos[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
        patches = nn.functional.interpolate(patches, size=grid, mode="bicubic", antialias=True)
        return torch.cat([pos[:, :1], patches.permute(0, 2, 3, 1).reshape(1, -1, x.shape[-1])], 1).to(x.dtype)

    def forward(self, images):
        batch, _, h, w = images.shape
        if h % self.patch_size or w % self.patch_size:
            raise ValueError("Image dimensions must be multiples of the patch size")
        x = self.patch_embed(images)
        x = torch.cat([self.cls_token.expand(batch, -1, -1), x], dim=1)
        x = x + self.interpolate_pos_encoding(x, h, w)
        x = torch.cat([x[:, :1], self.register_tokens.expand(batch, -1, -1), x[:, 1:]], dim=1)
        for block in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)[:, 1 + self.num_register_tokens :]
