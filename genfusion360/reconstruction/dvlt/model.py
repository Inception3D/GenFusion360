# Modified for GenFusion360. See licenses/DVLT.txt and licenses/DVLT-third-party.md.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Déjà View Looping Transformer (DVLT).

A recurrent transformer that loops shared attention blocks with discrete
depth indexing:

  z_0 = DINOv2 patch features
  for k in active_steps: z = block(z, k)
  z_final → decoder heads → rays, depth, camera poses

Each step k has a learned embedding. Training uses N_max steps with
stochastic depth (randomly dropping to N_min), so the model learns to
produce valid outputs from any step count in [N_min, N_max]. At
inference, the model runs a fixed number of steps (``inference_steps``
when ``k_sampling="linspace"``, otherwise ``num_steps``).

:class:`LoopedAABlock` alternates intra-frame attention (over the per-frame
tokens) with inter-frame ("global") attention over the flattened sequence,
applied recurrently with shared weights and step-conditioned depth scaling.
"""

import logging
from typing import Optional

import torch
from torch import Tensor, nn

from genfusion360.reconstruction.dvlt import (
    DINOv2,
    PositionGetter,
    RotaryPositionEmbedding2D,
)
from genfusion360.reconstruction.dvlt.constants import CameraModel

from .blocks import LoopedAABlock
from .heads import DecoderHead, SimpleCameraHead
from .priors import intrinsics_to_vector, normalize_depth, poses_to_vector

logger = logging.getLogger(__name__)


_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


def _slice_expand_flatten(token: Tensor, B: int, S: int) -> Tensor:
    """Expand a (1, 2, X, C) token for B batches and S sequences.

    Index 0 is used for the first frame, index 1 for the remaining S-1 frames.
    """
    first = token[:, 0:1].expand(B, 1, -1, -1)
    rest = token[:, 1:2].expand(B, S - 1, -1, -1)
    return torch.cat([first, rest], dim=1).reshape(B * S, *token.shape[2:])


class DVLTModel(nn.Module):
    """Déjà View Looping Transformer with block-recurrent attention.

    Training: N_max fixed steps with stochastic depth dropping to N_min.
    Inference: fixed step count (``inference_steps`` or ``num_steps``).
    """

    def __init__(self, *, enable_cond=True, decode_chunk_size=128):
        super().__init__()
        # DINOv2-B/14 with four registers. The GS training path omits the two prior tokens.
        img_size, patch_size, embed_dim, num_heads = 1008, 14, 768, 12
        num_register_tokens = 4
        num_steps, min_steps = 16, 8
        decoder_depth, decoder_embed_dim, decoder_num_heads = 2, 384, 6
        cond_depth_hidden_ratio = 2
        self.img_size = img_size
        self.patch_size, self.embed_dim = patch_size, embed_dim
        self.min_steps, self.num_steps, self.inference_steps = min_steps, num_steps, num_steps
        self.decode_chunk_size = decode_chunk_size
        self.k_sampler_beta_a, self.k_sampler_beta_b = 2, 1
        self._sd_rng = torch.Generator(device="cpu")
        self.patch_embed_encoder = DINOv2(patch_size, num_register_tokens)

        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.position_getter = PositionGetter()

        self.num_register_tokens = num_register_tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        nn.init.normal_(self.camera_token, std=1e-6)
        self.register_token = nn.Parameter(torch.randn(1, 1, num_register_tokens, embed_dim))
        nn.init.normal_(self.register_token, std=1e-6)

        # Token layout with conditioning: [camera, registers, pose, intrinsics, patches].
        # The pose / intrinsics slots are learnable null tokens (like registers) that
        # receive the prior embedding on top when the corresponding flag is set, so
        # the sequence shape is identical with and without priors. Depth is embedded
        # per patch and added to the DINOv2 patch tokens (Pow3R / WorldMirror style).
        self.enable_cond = enable_cond
        self.patch_start_idx = 1 + num_register_tokens + (2 if enable_cond else 0)
        if enable_cond:
            self.pose_null_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
            self.intr_null_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
            nn.init.normal_(self.pose_null_token, std=1e-6)
            nn.init.normal_(self.intr_null_token, std=1e-6)
            self.pose_embed = nn.Sequential(
                nn.Linear(7, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
            )
            self.intr_embed = nn.Sequential(
                nn.Linear(4, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim)
            )
            hidden = cond_depth_hidden_ratio * embed_dim
            # Conv(k=p, s=p) == PixelUnshuffle(p) + Linear over the p*p depth values.
            self.depth_embed = nn.Sequential(
                nn.Conv2d(1, hidden, kernel_size=patch_size, stride=patch_size),
                nn.GELU(),
                nn.Conv2d(hidden, embed_dim, kernel_size=1),
            )
            # Zero-init the output layers so a freshly enabled conditioning path
            # reproduces the unconditioned model at step 0 (up to the two extra
            # near-zero tokens), which matters when starting from a checkpoint
            # trained without priors.
            for mod in (self.pose_embed[-1], self.intr_embed[-1], self.depth_embed[-1]):
                nn.init.zeros_(mod.weight)
                nn.init.zeros_(mod.bias)

        self.recurrent_blocks = nn.ModuleList([LoopedAABlock(embed_dim, num_heads, self.rope)])

        _decoder_kw = dict(
            in_dim=embed_dim,
            embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            patch_size=patch_size,
            rope=self.rope,
        )
        self.ray_decoder = DecoderHead(out_dim=6, head_type="linear", **_decoder_kw)
        self.depth_decoder = DecoderHead(out_dim=2, head_type="conv", **_decoder_kw)
        self.camera_head = SimpleCameraHead(
            in_dim=decoder_embed_dim, hidden_dim=decoder_embed_dim, pose_dim=9
        )

        self.register_buffer(
            "_resnet_mean", torch.FloatTensor(_RESNET_MEAN).view(1, 1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_resnet_std", torch.FloatTensor(_RESNET_STD).view(1, 1, 3, 1, 1), persistent=False
        )

    def enable_gradient_checkpointing(self):
        from torch.utils.checkpoint import checkpoint

        def wrap(fn):
            def run(*args, **kwargs):
                if self.training and torch.is_grad_enabled():
                    return checkpoint(fn, *args, use_reentrant=False, **kwargs)
                return fn(*args, **kwargs)

            return run

        self.patch_embed_encoder.use_checkpoint = True
        for module in (*self.recurrent_blocks, self.ray_decoder, self.depth_decoder):
            module.forward = wrap(module.forward)

    def _normalize_images(self, images: Tensor) -> Tensor:
        return (images - self._resnet_mean) / self._resnet_std

    def _encode_images(self, images: Tensor) -> Tensor:
        B, S, C, H, W = images.shape
        images = self._normalize_images(images).view(B * S, C, H, W)
        return self.patch_embed_encoder(images)

    def _get_rope_positions(self, BS, H, W, device):
        pos = self.position_getter(BS, H // self.patch_size, W // self.patch_size, device) + 1
        special = torch.zeros(BS, self.patch_start_idx, 2, device=device, dtype=pos.dtype)
        return torch.cat([special, pos], dim=1)

    def _sample_K(self, rng) -> int:
        """Sample K from Beta(a, b) scaled to [min_steps, num_steps] with round-to-bin.

        E[K] = min_steps + a/(a+b) * (num_steps - min_steps). Uses the gamma-ratio
        identity Beta(a, b) = Gamma(a) / (Gamma(a) + Gamma(b)) with integer shapes
        (sum of Exp(1) samples), so the call can be piped through ``rng`` to sync
        K across DDP ranks when desired.
        """
        a, b = self.k_sampler_beta_a, self.k_sampler_beta_b
        e = torch.empty(a + b).exponential_(generator=rng)
        ga = e[:a].sum()
        gb = e[a:].sum()
        m = (ga / (ga + gb)).item()
        span = self.num_steps - self.min_steps
        return self.min_steps + min(int(round(m * span)), span)

    def _interval_step(self, x, t_now, t_next, rope_pos, B, S):
        t_pair = torch.tensor([[t_now, t_next]], device=x.device, dtype=torch.float32)
        return self.recurrent_blocks[0](x, t_pair.expand(B * S, -1), t_pair.expand(B, -1), rope_pos, B, S)

    def _solve_train(self, x, rope_pos, B, S, step=0):
        self._sd_rng.manual_seed(42 + step)
        rng = self._sd_rng
        K = self._sample_K(rng)
        ts = torch.linspace(0.0, 1.0, K).tolist()
        for i in range(K):
            t_now = ts[i]
            t_next = ts[i + 1] if i + 1 < K else 1.0
            x = self._interval_step(x, t_now, t_next, rope_pos, B, S)
        return x

    def _decode(self, features, H, W, B, S, rope_pos, camera_model):
        BS = B * S
        chunk = self.decode_chunk_size if self.decode_chunk_size is not None else BS

        ray_chunks: list[Tensor] = []
        depth_chunks: list[Tensor] = []
        cam_token_chunks: list[Tensor] = []
        # Convolution heads use projection-specific padding. The solver has
        # already fused ALL views jointly; split only this per-view decode,
        # at projection transitions as well as the memory chunk limit.
        # Contiguous runs preserve both frame and batch ordering, including
        # camera tokens, without changing homogeneous-batch behaviour.
        flat_models = camera_model.reshape(BS)
        transitions = (flat_models[1:] != flat_models[:-1]).nonzero().flatten() + 1
        boundaries = [0, *transitions.tolist(), BS]
        ranges = [
            (start, min(start + chunk, hi))
            for lo, hi in zip(boundaries[:-1], boundaries[1:])
            for start in range(lo, hi, chunk)
        ]
        for start, end in ranges:
            f = features[start:end]
            p = rope_pos[start:end]
            model_chunk = flat_models[start:end]
            _dec_kw = dict(H=H, W=W, patch_start_idx=self.patch_start_idx, pos=p, camera_model=model_chunk)
            ray_out_c, ray_features_c = self.ray_decoder(f, **_dec_kw)
            depth_out_c, _ = self.depth_decoder(f, **_dec_kw)
            ray_chunks.append(ray_out_c)
            depth_chunks.append(depth_out_c)
            cam_token_chunks.append(ray_features_c[:, 0])

        ray_out = ray_chunks[0] if len(ray_chunks) == 1 else torch.cat(ray_chunks, dim=0)
        depth_out = depth_chunks[0] if len(depth_chunks) == 1 else torch.cat(depth_chunks, dim=0)

        pred_rays = ray_out.movedim(1, -1).contiguous()
        pred_rays = pred_rays.view(B, S, H, W, 6)
        pred_rays = torch.cat(
            [torch.nn.functional.normalize(pred_rays[..., :3], dim=-1), pred_rays[..., 3:]], dim=-1
        )

        # The checkpoint uses clamped exponentiation for metric range and exp + 1 for confidence.
        raw = depth_out.movedim(1, -1).contiguous()
        pred_depth = torch.exp(raw[..., :1].clamp(max=15.0)).view(B, S, H, W, 1)
        depth_conf = (torch.exp(raw[..., 1]) + 1.0).view(B, S, H, W)

        # World points derived from depth + ray (origin + direction * depth).
        pred_points = pred_rays[..., 3:6] + pred_rays[..., :3] * pred_depth

        predictions = {
            "world_points": pred_points,
            "depth": pred_depth,
            "depth_conf": depth_conf,
            "rays": pred_rays,
        }
        cam_tokens = cam_token_chunks[0] if len(cam_token_chunks) == 1 else torch.cat(cam_token_chunks, dim=0)
        predictions["pose_enc"] = self.camera_head(cam_tokens, B, S)
        return predictions

    @staticmethod
    def _touch_params(module: nn.Module, like: Tensor) -> Tensor:
        """Zero scalar that depends on every parameter of ``module``.

        Keeps skipped prior embeddings inside the autograd graph so DDP (with
        ``find_unused_parameters=False``) still sees a gradient bucket for
        them on steps where the corresponding flag is off.
        """
        acc = like.new_zeros(())
        for p in module.parameters():
            acc = acc + p.reshape(-1)[0].to(acc.dtype) * 0.0
        return acc

    def _resolve_cond_flags(self, cond_flags, camera_model: Tensor) -> tuple[int, int, int]:
        """Normalize ``[pose, depth, intrinsics]`` flags; intrinsics are meaningless on ERP."""
        if not self.enable_cond or cond_flags is None:
            return (0, 0, 0)
        flags = [int(bool(f)) for f in cond_flags]
        assert len(flags) == 3, f"cond_flags must be [pose, depth, intrinsics], got {cond_flags}"
        if bool((camera_model == CameraModel.EQUIRECTANGULAR.value).any()):
            flags[2] = 0
        return tuple(flags)

    def build_priors(self, batch, H: int, W: int, cond_flags, prior_depth: Optional[Tensor] = None):
        """Turn batch fields into the scale-free prior representations.

        Args:
            batch: needs ``EXTRINSICS_C2W`` / ``INTRINSICS`` / ``DEPTHS`` (+ optional
                ``POINT_MASKS``) for every flag that is set.
            prior_depth: optional ``(B, S, H, W)`` replacement for ``batch[DEPTHS]``
                (e.g. a corrupted training prior or a monocular estimate).

        Returns:
            ``(pose_vec (B,S,7) | None, depth_norm (B,S,H,W) | None, intr_vec (B,S,4) | None)``.
        """
        pose_vec = depth_norm = intr_vec = None
        if cond_flags[0]:
            pose_vec = poses_to_vector(batch["extrinsics_c2w"])
        if cond_flags[1]:
            depth = prior_depth if prior_depth is not None else batch["depths"]
            if depth.shape[-2:] != (H, W):
                B, S = depth.shape[:2]
                depth = torch.nn.functional.interpolate(
                    depth.reshape(B * S, 1, *depth.shape[-2:]).float(), size=(H, W), mode="nearest"
                ).reshape(B, S, H, W)
            valid = None if prior_depth is not None else batch.get("point_masks")
            depth_norm = normalize_depth(depth, valid)
        if cond_flags[2]:
            intr_vec = intrinsics_to_vector(batch["intrinsics"], H, W)
        return pose_vec, depth_norm, intr_vec

    def _assemble_tokens(self, z_0: Tensor, B: int, S: int, H: int, W: int, priors, cond_flags) -> Tensor:
        """Build the per-frame token sequence, injecting priors when enabled."""
        register_token = self.register_token.expand(B, S, -1, -1).reshape(B * S, self.num_register_tokens, -1)
        camera_token = _slice_expand_flatten(self.camera_token, B, S)
        if not self.enable_cond:
            return torch.cat([camera_token, register_token, z_0], dim=1)

        pose_vec, depth_norm, intr_vec = priors if priors is not None else (None, None, None)
        BS = B * S
        C = z_0.shape[-1]

        pose_token = self.pose_null_token.expand(BS, 1, 1, C).reshape(BS, 1, C).to(z_0.dtype)
        if cond_flags[0] and pose_vec is not None:
            pose_token = pose_token + self.pose_embed(pose_vec.reshape(BS, 7).to(z_0.dtype)).unsqueeze(1)
        else:
            pose_token = pose_token + self._touch_params(self.pose_embed, z_0)

        intr_token = self.intr_null_token.expand(BS, 1, 1, C).reshape(BS, 1, C).to(z_0.dtype)
        if cond_flags[2] and intr_vec is not None:
            intr_token = intr_token + self.intr_embed(intr_vec.reshape(BS, 4).to(z_0.dtype)).unsqueeze(1)
        else:
            intr_token = intr_token + self._touch_params(self.intr_embed, z_0)

        if cond_flags[1] and depth_norm is not None:
            d = depth_norm.reshape(BS, 1, H, W).to(z_0.dtype)
            z_0 = z_0 + self.depth_embed(d).flatten(2).transpose(1, 2)
        else:
            z_0 = z_0 + self._touch_params(self.depth_embed, z_0)

        return torch.cat([camera_token, register_token, pose_token, intr_token, z_0], dim=1)

    def forward_train(self, images, camera_model, step: int = 0, priors=None, cond_flags=(0, 0, 0)):
        B, S, _, H, W = images.shape
        z_0 = self._encode_images(images)
        x = self._assemble_tokens(z_0, B, S, H, W, priors, cond_flags)
        rope_pos = self._get_rope_positions(B * S, H, W, images.device)
        features = self._solve_train(x, rope_pos, B, S, step=step)
        return self._decode(features, H, W, B, S, rope_pos, camera_model)

    @torch.no_grad()
    def forward_inference(
        self, images, camera_model, priors=None, cond_flags=(0, 0, 0), return_features=False
    ):
        """Run 16 iterations and optionally expose the four maps used by the Gaussian head."""
        B, S, _, H, W = images.shape
        z = self._encode_images(images)
        x = self._assemble_tokens(z, B, S, H, W, priors, cond_flags)
        rope = self._get_rope_positions(B * S, H, W, images.device)
        ts = torch.linspace(0.0, 1.0, self.inference_steps).tolist()
        features = [z]
        for i, t in enumerate(ts):
            x = self._interval_step(x, t, ts[min(i + 1, len(ts) - 1)], rope, B, S)
            if return_features and i + 1 in (4, 8, 16):
                features.append(x[:, self.patch_start_idx :])
        outputs = self._decode(x, H, W, B, S, rope, camera_model)
        if return_features:
            ph, pw = H // self.patch_size, W // self.patch_size
            outputs["features"] = torch.cat(
                [v.reshape(B, S, ph, pw, -1).permute(0, 1, 4, 2, 3) for v in features], dim=2
            )
        return outputs

    def forward(self, batch, step: int = 0, cond_flags=None, prior_depth: Optional[Tensor] = None):
        """
        Args:
            batch: dict with ``IMAGES`` and, for every enabled prior, the matching
                GT / user-supplied field (``EXTRINSICS_C2W``, ``DEPTHS``, ``INTRINSICS``).
            cond_flags: ``[pose, depth, intrinsics]`` 0/1 flags. Ignored unless the
                model was built with ``enable_cond=True``.
            prior_depth: optional depth map used instead of ``batch[DEPTHS]`` as the
                depth prior.
        """
        images = batch["images"]
        camera_model = batch.get("camera_model")
        if camera_model is None:
            camera_model = torch.full(
                images.shape[:2], CameraModel.PINHOLE.value, device=images.device, dtype=torch.long
            )
        flags = self._resolve_cond_flags(cond_flags, camera_model)
        priors = None
        if self.enable_cond and any(flags):
            priors = self.build_priors(batch, images.shape[-2], images.shape[-1], flags, prior_depth)
        if self.training:
            return self.forward_train(images, camera_model, step=step, priors=priors, cond_flags=flags)
        return self.forward_inference(images, camera_model, priors=priors, cond_flags=flags)
