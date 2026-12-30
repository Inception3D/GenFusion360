# Modified for GenFusion360. See licenses/DVLT.txt and licenses/DVLT-third-party.md.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Depth-scaled attention blocks and recurrent AA block for the DVLT model."""

import math

import torch
from torch import Tensor, nn

from .layers.attention import Attention
from .layers.block import DropPath, LayerScale, Mlp


class IntervalDepthScaling(nn.Module):
    """Learned scaling conditioned on an interval (t_now, t_next) in [0, 1]^2.

    Embeds both endpoints with sinusoidal frequencies, concatenates, and
    projects to per-channel scale vectors centered at 1. The model sees
    both where it is and where the next step lands, enabling dt-aware
    gating for adaptive step counts. Zero-initialized output so the gate
    starts at identity regardless of (t_now, t_next).
    """

    def __init__(self, dim: int, hidden_dim: int = 64, num_gates: int = 3):
        super().__init__()
        half = hidden_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half).float() / half)
        self.register_buffer("freqs", freqs)
        self.proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_gates * dim),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def _sinusoidal(self, val: Tensor) -> Tensor:
        args = val.unsqueeze(-1) * self.freqs
        return torch.cat([args.cos(), args.sin()], dim=-1)

    def forward(self, t_pair: Tensor) -> Tensor:
        """t_pair: (B, 2) float — [t_now, t_next]."""
        t_now, t_next = t_pair[:, 0], t_pair[:, 1]
        emb = torch.cat([self._sinusoidal(t_now), self._sinusoidal(t_next)], dim=-1)
        return self.proj(emb) + 1


class DepthScaledAttentionBlock(nn.Module):
    """Gate both residuals and the output using the current time interval."""

    def __init__(self, dim, num_heads, rope):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qk_norm=True, rope=rope)
        self.ls1 = LayerScale(dim, init_values=0.01)
        self.drop1 = DropPath(0.1)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, 4 * dim)
        self.ls2 = LayerScale(dim, init_values=0.01)
        self.drop2 = DropPath(0.1)
        self.depth_scale = IntervalDepthScaling(dim)

    def forward(self, x, k, pos=None):
        attn, mlp, out = self.depth_scale(k).unsqueeze(1).chunk(3, dim=-1)
        x = x + self.drop1(attn * self.ls1(self.attn(self.norm1(x), pos=pos)))
        x = x + self.drop2(mlp * self.ls2(self.mlp(self.norm2(x))))
        return out * x


class LoopedAABlock(nn.Module):
    """Alternate within-view and global attention using the same weights at every step."""

    def __init__(self, dim, num_heads, rope):
        super().__init__()
        self.frame_attn = DepthScaledAttentionBlock(dim, num_heads, rope)
        self.global_attn = DepthScaledAttentionBlock(dim, num_heads, None)

    def forward(self, x, k_frame, k_batch, rope_pos, B, S):
        _, P, C = x.shape
        x = self.frame_attn(x.reshape(B * S, P, C), k_frame, pos=rope_pos.reshape(B * S, P, 2))
        x = self.global_attn(x.reshape(B, S * P, C), k_batch)
        return x.reshape(B * S, P, C)
