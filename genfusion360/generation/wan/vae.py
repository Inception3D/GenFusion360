# Modified for GenFusion360. See licenses/DiffSynth-Apache-2.0.txt.
"""Wan2.1 VAE for independent views. Each input uses only the first video frame."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CausalConv3d(nn.Conv3d):
    """Preserve Wan's original kernel layout and left padding for a single frame."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x):
        return super().forward(F.pad(x, self._padding))


class RMSNorm(nn.Module):
    def __init__(self, dim, images=True):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones((dim, 1, 1) if images else (dim, 1, 1, 1)))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class Upsample(nn.Upsample):
    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    def __init__(self, dim, up, *, up_channels=None):
        super().__init__()
        if up:
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, up_channels or dim // 2, 3, padding=1),
            )
        else:
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))

    def forward(self, x):
        return self.resample(x.squeeze(2)).unsqueeze(2)


class Wan21Downsample(Resample):
    def forward(self, x):
        # Keep the original frame folding. Squeezing T changes CUDA strides and BF16 rounding.
        frames = rearrange(x, "b c t h w -> (b t) c h w")
        return rearrange(self.resample(frames), "(b t) c h w -> b c t h w", t=x.shape[2])


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        # Keep the identity dropout slot for Wan's original state dict indices.
        self.residual = nn.Sequential(
            RMSNorm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Identity(),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        return self.residual(x) + self.shortcut(x)


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        b, c, _, h, w = x.shape
        y = self.norm(x.squeeze(2))
        q, k, v = self.to_qkv(y).reshape(b, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.squeeze(1).permute(0, 2, 1).reshape(b, c, h, w)
        return self.proj(y).unsqueeze(2) + x


def middle(dim):
    return nn.Sequential(ResidualBlock(dim, dim), AttentionBlock(dim), ResidualBlock(dim, dim))


def head(dim, channels):
    return nn.Sequential(RMSNorm(dim, images=False), nn.SiLU(), CausalConv3d(dim, channels, 3, padding=1))


class Encoder3d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = CausalConv3d(3, 96, 3, padding=1)
        layers = []
        in_dim = 96
        for i, dim in enumerate((96, 192, 384, 384)):
            layers.extend([ResidualBlock(in_dim, dim), ResidualBlock(dim, dim)])
            if i < 3:
                layers.append(Wan21Downsample(dim, up=False))
            in_dim = dim
        self.downsamples = nn.Sequential(*layers)
        self.middle = middle(384)
        self.head = head(384, 32)

    def forward(self, x):
        return self.head(self.middle(self.downsamples(self.conv1(x))))


class Decoder3d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = CausalConv3d(16, 384, 3, padding=1)
        self.middle = middle(384)
        layers = []
        in_dim = 384
        for i, dim in enumerate((384, 384, 192, 96)):
            layers.extend([ResidualBlock(in_dim, dim), ResidualBlock(dim, dim), ResidualBlock(dim, dim)])
            if i < 3:
                layers.append(Resample(dim, up=True))
                in_dim = dim // 2
        self.upsamples = nn.Sequential(*layers)
        self.head = head(96, 3)

    def forward(self, x):
        return self.head(self.upsamples(self.middle(self.conv1(x))))


class WanVideoVAE(nn.Module):
    """The published 16-channel VAE, evaluated independently at each view."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder3d()
        self.conv1 = CausalConv3d(32, 32, 1)
        self.conv2 = CausalConv3d(16, 16, 1)
        self.decoder = Decoder3d()
        mean = [
            -0.7571,
            -0.7089,
            -0.9113,
            0.1075,
            -0.1745,
            0.9653,
            -0.1517,
            1.5508,
            0.4134,
            -0.0715,
            0.5517,
            -0.3632,
            -0.1922,
            -0.9497,
            0.2503,
            -0.2921,
        ]
        std = [
            2.8184,
            1.4541,
            2.3275,
            2.6558,
            1.2196,
            1.7708,
            2.6052,
            2.0743,
            3.2687,
            2.1526,
            2.8652,
            1.5579,
            1.6382,
            1.1253,
            2.8251,
            1.9160,
        ]

        self.register_buffer("mean", torch.tensor(mean).view(1, 16, 1, 1, 1), persistent=False)
        self.register_buffer("inv_std", (1.0 / torch.tensor(std)).view(1, 16, 1, 1, 1), persistent=False)

    def encode(self, frame):
        """[1,3,H,W] -> [16,1,H/8,W/8]."""
        x = frame.to(self.mean).unsqueeze(2)
        mu = self.conv1(self.encoder(x)).chunk(2, dim=1)[0]
        return ((mu - self.mean) * self.inv_std)[0]

    def decode(self, latent):
        """[16,1,H/8,W/8] -> [1,3,H,W]."""
        z = latent.to(self.mean).unsqueeze(0) / self.inv_std + self.mean
        return self.decoder(self.conv2(z)).squeeze(2).clamp_(-1, 1)
