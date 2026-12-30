# Modified for GenFusion360. See licenses/.
"""Source, ray, render and text conditioning for the multiview generator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from .rays import packed_raymaps
from .wan.loader import vae_state
from .wan.vae import WanVideoVAE


def load_wan_vae(
    path: str | Path, device: torch.device, dtype: torch.dtype = torch.bfloat16, *, version="2.1"
):
    if version == "2.2":
        from .wan.vae22 import Wan22VAE

        vae = Wan22VAE()
    elif version == "2.1":
        vae = WanVideoVAE()
    else:
        raise ValueError(f"Unknown VAE version {version}")
    vae.load_state_dict(vae_state(path), strict=True)
    return vae.to(device=device, dtype=dtype).eval().requires_grad_(False)


def frames_to_tensor(frames_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 ``[F, H, W, 3]`` -> float ``[F, 3, H, W]`` in [-1, 1]."""
    frames = torch.from_numpy(np.ascontiguousarray(frames_uint8)).to(device)
    return frames.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


def tensor_to_uint8(frames: torch.Tensor) -> np.ndarray:
    """float ``[F, 3, H, W]`` in [-1, 1] -> uint8 ``[F, H, W, 3]``."""
    return ((frames.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


class Conditioner:
    def __init__(self, vae, text, device):
        self.vae = vae
        self.device = device
        self.text = text
        self.stride = getattr(vae, "stride", 8)
        self._zero_latent = {}

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """[F,3,H,W] -> [C,F,h,w], one view at a time to bound memory."""
        return torch.cat([self.vae.encode(frame) for frame in frames.split(1)], dim=1).float()

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[C,F,h,w] -> [F,3,H,W] in [-1, 1]."""
        return torch.cat([self.vae.decode(z) for z in latents.split(1, dim=1)]).float()

    def zero_latent(self, height: int, width: int) -> torch.Tensor:
        key = (height, width)
        if key not in self._zero_latent:
            black = torch.zeros(1, 3, height, width, device=self.device)
            self._zero_latent[key] = self.encode(black)[:, 0]  # [C, h, w]
        return self._zero_latent[key]

    def build(
        self, sample: dict, latents_clean: torch.Tensor, *, skip_content: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Condition tensors (batch of one) from a dataset sample and its clean latents ``[C, F, h, w]``."""
        num_frames, h, w = latents_clean.shape[1:]
        c = latents_clean.shape[0]
        height, width = sample["frames"].shape[1:3]
        is_source = torch.from_numpy(np.asarray(sample["is_source"], dtype=bool)).to(self.device)
        is_erp = torch.from_numpy(np.asarray(sample["is_erp"], dtype=bool)).to(self.device)
        mask = is_source.float().view(1, num_frames, 1, 1).expand(4, num_frames, h, w)
        zero = self.zero_latent(height, width)[:, None].expand(c, num_frames, h, w)
        cond_latent = torch.where(is_source.view(1, num_frames, 1, 1), latents_clean, zero)
        y = torch.cat([mask, cond_latent], dim=0)[None]
        c2w = torch.from_numpy(np.asarray(sample["c2w"], dtype=np.float32)).to(self.device)
        intrinsics = torch.from_numpy(np.asarray(sample["K"], dtype=np.float32)).to(self.device)
        raymap = packed_raymaps(c2w, intrinsics, is_erp, height, width, ray_stride=self.stride // 8)[None]
        flag = is_erp.float().view(1, 1, num_frames, 1, 1).expand(1, 1, num_frames, h, w)
        out = dict(y=y, raymap=raymap, flag=flag, is_source=is_source, is_erp=is_erp)
        out["render"] = self.render_channels(sample, num_frames, h, w, skip_content=skip_content)
        # loss mask on the latent-cell grid: a cell whose pixels are mostly invalid in the GT (black bands, missing
        # mesh) gets no loss. Sources without validity information count as fully valid. Unseen-but-valid regions
        # keep their loss: they must be generated.
        if "valid" in sample:
            valid = torch.from_numpy(np.asarray(sample["valid"], dtype=np.float32)).to(self.device)[
                :, None
            ]  # [F, 1, H, W]
            frac = torch.nn.functional.avg_pool2d(
                valid, kernel_size=self.stride * 2, stride=self.stride * 2
            )  # [F, 1, h/2, w/2]
            frac = torch.nn.functional.interpolate(
                frac, size=(h, w), mode="nearest"
            )  # back to the latent grid
            out["loss_mask"] = (frac[:, 0] >= 0.5).float()[None]  # [1, F, h, w]
        else:
            out["loss_mask"] = torch.ones(1, num_frames, h, w, device=self.device)
        return out

    def render_channels(
        self, sample: dict, num_frames: int, h: int, w: int, *, skip_content: bool = False
    ) -> torch.Tensor:
        """Render latent + confidence on the latent grid. Slots without a render (inputs, a dropped / failed
        sample: ``render_ok`` False) get the black-frame latent and confidence 0 -- the same content-free value
        ``drop_conditions`` writes, so the CFG branch and the render dropout share one representation."""
        height, width = sample["frames"].shape[1:3]
        lat = self.zero_latent(height, width)[:, None].repeat(1, num_frames, 1, 1)  # [C, F, h, w]
        conf = torch.zeros(1, num_frames, h, w, device=self.device)
        if not skip_content and sample.get("render_ok", False):
            has = torch.from_numpy(np.asarray(sample["render_conf"]).reshape(num_frames, -1).max(1) > 0).to(
                self.device
            )
            has &= ~torch.from_numpy(np.asarray(sample["is_source"], dtype=bool)).to(self.device)
            if bool(has.any()):
                idx = torch.nonzero(has).flatten()
                lat[:, idx] = self.encode(
                    frames_to_tensor(np.asarray(sample["render_rgb"])[idx.cpu().numpy()], self.device)
                )
                rc = torch.from_numpy(
                    np.asarray(sample["render_conf"], dtype=np.float32)[idx.cpu().numpy()]
                ).to(self.device)[:, None]
                conf[0, idx] = torch.nn.functional.adaptive_avg_pool2d(rc, (h, w))[:, 0]
        return torch.cat([lat, conf], dim=0)[None]


def drop_conditions(cond, zero_latent):
    """Remove image content, preserve camera rays, projection flags and source masks."""
    c = zero_latent.shape[0]
    y = cond["y"].clone()
    y[:, -c:] = zero_latent.to(y.dtype)[None, :, None]
    render = torch.zeros_like(cond["render"])
    render[:, :c] = zero_latent.to(render.dtype)[None, :, None]
    return {**cond, "y": y, "render": render}
