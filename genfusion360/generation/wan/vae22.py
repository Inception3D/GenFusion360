# Modified for GenFusion360. See licenses/DiffSynth-Apache-2.0.txt.
"""Wan2.2 TI2V autoencoder, specialized to independent first frames."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .vae import CausalConv3d, ResidualBlock, Resample, head, middle


class DownStage(nn.Module):
    def __init__(self, src, dst, *, down, temporal):
        super().__init__()
        self.channels = dst
        self.down = down
        self.temporal = temporal
        layers = [ResidualBlock(src, dst), ResidualBlock(dst, dst)]
        if down:
            layers.append(Resample(dst, up=False))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, x):
        # On the first frame, the temporal shortcut averages against left zero padding.
        shortcut = F.pad(x, (0, 0, 0, 0, 1, 0)) if self.temporal else x
        factor = 2 if self.down else 1
        shortcut = rearrange(shortcut, "b c t (h p) (w q) -> b (c t p q) h w", p=factor, q=factor)
        shortcut = shortcut.unflatten(1, (self.channels, -1)).mean(2, keepdim=True)
        return self.downsamples(x) + shortcut


class UpStage(nn.Module):
    def __init__(self, src, dst, *, up, temporal):
        super().__init__()
        self.up = up
        self.temporal = 2 if temporal else 1
        self.repeats = dst * 4 * self.temporal // src
        layers = [ResidualBlock(src, dst), ResidualBlock(dst, dst), ResidualBlock(dst, dst)]
        if up:
            layers.append(Resample(dst, up=True, up_channels=dst))
        self.upsamples = nn.Sequential(*layers)

    def forward(self, x):
        result = self.upsamples(x)
        if not self.up:
            return result
        # Keep only the last time slice of the duplicated shortcut for an independent frame.
        shortcut = rearrange(
            x.repeat_interleave(self.repeats, dim=1),
            "b (c t p q) 1 h w -> b c t (h p) (w q)",
            t=self.temporal,
            p=2,
            q=2,
        )
        return result + shortcut[:, :, -1:]


class Wan22VAE(nn.Module):
    stride = 16

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential()
        self.encoder.add_module("conv1", CausalConv3d(12, 160, 3, padding=1))
        widths = [160, 160, 320, 640, 640]
        self.encoder.add_module(
            "downsamples",
            nn.Sequential(
                *(
                    DownStage(a, b, down=i < 3, temporal=i in (1, 2))
                    for i, (a, b) in enumerate(zip(widths, widths[1:]))
                )
            ),
        )
        self.encoder.add_module("middle", middle(640))
        self.encoder.add_module("head", head(640, 96))
        self.conv1 = CausalConv3d(96, 96, 1)
        self.conv2 = CausalConv3d(48, 48, 1)
        self.decoder = nn.Sequential()
        self.decoder.add_module("conv1", CausalConv3d(48, 1024, 3, padding=1))
        self.decoder.add_module("middle", middle(1024))
        widths = [1024, 1024, 1024, 512, 256]
        self.decoder.add_module(
            "upsamples",
            nn.Sequential(
                *(UpStage(a, b, up=i < 3, temporal=i < 2) for i, (a, b) in enumerate(zip(widths, widths[1:])))
            ),
        )
        self.decoder.add_module("head", head(256, 12))
        # fmt: off
        mean = [
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799,  0.0174,  0.1838,  0.1557,
            -0.1382,  0.0542,  0.2813,  0.0891,  0.1570, -0.0098,  0.0375, -0.1825,
            -0.2246, -0.1207, -0.0698,  0.5109,  0.2665, -0.2108, -0.2158,  0.2502,
            -0.2055, -0.0322,  0.1109,  0.1567, -0.0729,  0.0899, -0.2799, -0.1230,
            -0.0313, -0.1649,  0.0117,  0.0723, -0.2839, -0.2083, -0.0520,  0.3748,
            0.0152,  0.1957,  0.1433, -0.2944,  0.3573, -0.0548, -0.1681, -0.0667
        ]
        std = [
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
            0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
            0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
            0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
            0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
            0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744
        ]
        # fmt: on
        self.register_buffer("mean", torch.tensor(mean).view(1, 48, 1, 1, 1), persistent=False)
        self.register_buffer("inv_std", (1 / torch.tensor(std)).view(1, 48, 1, 1, 1), persistent=False)

    def encode(self, frame):
        x = rearrange(frame.to(self.mean), "b c (h q) (w r) -> b (c r q) 1 h w", q=2, r=2)
        mu = self.conv1(self.encoder(x)).chunk(2, dim=1)[0]
        return ((mu - self.mean) * self.inv_std)[0]

    def decode(self, latent):
        z = latent.to(self.mean).unsqueeze(0) / self.inv_std + self.mean
        pixels = self.decoder(self.conv2(z))
        return rearrange(pixels, "b (c r q) 1 h w -> b c (h q) (w r)", q=2, r=2).clamp_(-1, 1)
