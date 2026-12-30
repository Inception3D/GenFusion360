# Modified for GenFusion360. See licenses/.
"""Wan multiview generators with packed camera rays and reconstruction conditions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint
from einops import rearrange

from .wan.dit import WanModel, sinusoidal_embedding_1d
from .wan.loader import load_dit


def expand_patch_embedding(dit: WanModel, extra_channels: int) -> None:
    source = dit.patch_embedding
    new_in = source.in_channels + extra_channels
    replacement = nn.Conv3d(
        new_in,
        source.out_channels,
        kernel_size=source.kernel_size,
        stride=source.stride,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    with torch.no_grad():
        replacement.weight.zero_()
        replacement.weight[:, : source.in_channels].copy_(source.weight)
        if source.bias is not None:
            replacement.bias.copy_(source.bias)
    dit.patch_embedding = replacement
    dit.in_dim = new_in


def block_forward(block, tokens, context, t_mod, freqs, mask=None):
    """Stage offloaded frozen weights for just this block, including during recomputation."""
    if block.modulation.device != tokens.device:
        moved = {
            name: p.to(tokens.device) for name, p in block.named_parameters() if p.device != tokens.device
        }
        return torch.func.functional_call(block, moved, (tokens, context, t_mod, freqs, mask))
    return block(tokens, context, t_mod, freqs, mask)


def wrap_panorama(tokens, freqs, erp, h, w):
    """Wrap the horizontal seam with matching RoPE, hiding copies of pinhole edges."""
    b, frames = erp.shape

    def wrap(grid, axis):
        return torch.cat((grid.narrow(axis, w - 1, 1), grid, grid.narrow(axis, 0, 1)), dim=axis)

    tokens = wrap(tokens.reshape(b, frames, h, w, -1), 3).flatten(1, 3)
    freqs = wrap(freqs.reshape(frames, h, w, 1, -1), 2).flatten(0, 2)
    mask = None
    if not bool(erp.all()):
        columns = torch.arange(w + 2, device=erp.device)
        keep = erp[..., None] | ((columns > 0) & (columns <= w))
        mask = keep[:, :, None].expand(-1, -1, h, -1).reshape(b, 1, 1, -1)
    return tokens, freqs, mask


class MVWan(nn.Module):
    def __init__(self, dit: WanModel):
        super().__init__()
        self.dit = dit
        self.pretrained_in_channels = dit.in_dim
        self.latent_channels = dit.out_dim
        self.erp_wrap = (dit.in_dim, dit.out_dim) == (534, 48)
        if (dit.in_dim, dit.out_dim) == (36, 16):
            expand_patch_embedding(dit, 6 * 8 * 8 + 1 + 17)
        elif not self.erp_wrap:
            raise ValueError("Expected Wan2.1 I2V or a full GenFusion360 5B checkpoint")
        self.gradient_checkpointing = False

    def place(self, device, offload=0):
        """Keep the last 'offload' frozen transformer blocks in host memory."""
        if not 0 <= offload <= len(self.dit.blocks):
            raise ValueError(f"offload must be between 0 and {len(self.dit.blocks)}")
        if not offload:
            return self.to(device)
        for name, module in self.dit.named_children():
            if name != "blocks":
                module.to(device)
        for i, block in enumerate(self.dit.blocks):
            if i < len(self.dit.blocks) - offload:
                block.to(device)
            else:
                for param in block.parameters():
                    if param.requires_grad:
                        param.data = param.data.to(device)
        return self

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        raymap: torch.Tensor,
        flag: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        render: torch.Tensor,
    ) -> torch.Tensor:
        """Predict flow velocity for the joint source and target slots."""
        dit = self.dit
        if render is None or render.shape[1] != self.latent_channels + 1:
            raise ValueError("Expected render latents and one confidence channel")
        parts = [x, y, raymap, flag, render]
        inp = torch.cat(parts, dim=1).to(dit.patch_embedding.weight.dtype)
        length = 512 if self.erp_wrap else 769
        if context.shape != (x.shape[0], x.shape[2], length, 4096):
            raise ValueError(f"Expected {length} conditioning tokens per view")
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).to(inp.dtype))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
        context = dit.text_embedding(context.to(inp.dtype))
        tokens = dit.patch_embedding(inp)  # [B, dim, f, h, w]
        f, h, w = tokens.shape[2:]
        tokens = rearrange(tokens, "b c f h w -> b (f h w) c").contiguous()
        # Zero-temporal RoPE (VGGT-Diff): every slot shares one time position, so
        # views are told apart only by their ray maps.
        f_freqs = torch.ones_like(dit.freqs[0][:f])
        freqs = (
            torch.cat(
                [
                    f_freqs.view(f, 1, 1, -1).expand(f, h, w, -1),
                    dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(tokens.device)
        )
        mask = None
        wrap = self.erp_wrap and bool(flag.any())
        if wrap:
            tokens, freqs, mask = wrap_panorama(tokens, freqs, flag[:, 0, :, 0, 0].bool(), h, w)
        checkpointing = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for block in dit.blocks:
            if checkpointing:
                tokens = torch.utils.checkpoint.checkpoint(
                    block_forward, block, tokens, context, t_mod, freqs, mask, use_reentrant=False
                )
            else:
                tokens = block_forward(block, tokens, context, t_mod, freqs, mask)
        if wrap:
            tokens = tokens.reshape(len(tokens), f, h, w + 2, -1)[:, :, :, 1:-1].flatten(1, 3)
        tokens = dit.head(tokens, t)
        return dit.unpatchify(tokens, (f, h, w))

    def parameter_groups(self, lr_backbone: float, lr_cond: float, weight_decay: float):
        cond, backbone = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("dit.patch_embedding."):
                cond.append(param)
            else:
                backbone.append(param)
        groups = [
            {
                "params": backbone,
                "lr": float(lr_backbone),
                "weight_decay": float(weight_decay),
                "name": "backbone",
            },
            {"params": cond, "lr": float(lr_cond), "weight_decay": 0.0, "name": "patch_embedding"},
        ]
        return groups


def build_mvwan(dit_path, resume=None, *, lora_config=None, dtype=torch.bfloat16):
    """Materialize only the active 14B layers. Keep trainable tensors in FP32."""
    from safetensors.torch import load_file

    from .lora import checkpoint_config, configure_lora, load_adapter

    if resume is not None:
        saved = checkpoint_config(resume)
        if not saved or (lora_config and saved != lora_config):
            raise ValueError(f"Incompatible GenFusion360 adapter {resume}")
        lora_config = saved
    if not lora_config:
        raise ValueError("Specify a LoRA configuration or an adapter checkpoint.")
    model = MVWan(load_dit(dit_path, dtype))
    configure_lora(model, lora_config)
    if resume is not None:
        load_adapter(model, load_file(resume))
    return model


def load_5b(path):
    """Load the full 5B EMA transformer and its 534-channel input projection."""
    from safetensors import safe_open
    from .wan.dit import precompute_freqs_cis_3d

    with torch.device("meta"):
        dit = WanModel(
            dim=3072,
            in_dim=534,
            ffn_dim=14336,
            out_dim=48,
            text_dim=4096,
            freq_dim=256,
            eps=1e-6,
            patch_size=(1, 2, 2),
            num_heads=24,
            num_layers=30,
            image_input=False,
        )
    dit.freqs = precompute_freqs_cis_3d(128)
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        meta = checkpoint.metadata() or {}
        if (
            "mvwan_sampler" in meta
            or "ema" not in meta
            or meta.get("mvwan_erp_wrap") != "1"
            or meta.get("mvwan_text_mode") != "per_view"
        ):
            raise ValueError(f"Expected a GenFusion360 5B 30k EMA checkpoint at {path}.")
        dit.load_state_dict(
            {k: checkpoint.get_tensor(k) for k in checkpoint.keys()}, strict=True, assign=True
        )
    return MVWan(dit).eval().requires_grad_(False)
