# Modified for GenFusion360. See licenses/.
"""Per-Gaussian rendering-error confidence for the GT-anchor model.

Each child Gaussian gets one scalar ``sigma`` = predicted Laplace scale of the
target-view rendering residual (see :func:`render_residual`). ``sigma`` is
rasterized like an extra colour channel (alpha-composited alongside RGB), so
the composited map is pixel-aligned with the render and can be consumed
downstream as "how far is this pixel from the truth".

The head reads DETACHED features by default: its NLL objective only trains
the head itself and never reshapes the shared anchor representation or
moves/hides Gaussians. See ``docs/flux_mini_gaussian_confidence_request.md``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Per-child decoded attributes fed to the head (all detached):
#   log(scales / radius) (3) | opacity logit (1) | (mean - cent) / radius (3)
#   | SH DC (3) | log radius (1)
CHILD_ATTR_DIM = 3 + 1 + 3 + 3 + 1


def _softplus_inverse(y: float) -> float:
    return math.log(math.expm1(y)) if y < 20.0 else y


class GaussianConfidenceHead(nn.Module):
    """Small MLP: (anchor feature, child attributes) -> sigma per child.

    ``sigma = softplus(raw) + sigma_min`` so ``log sigma`` never diverges; the
    last bias is initialised so every Gaussian starts at ``sigma_init``.
    ``sigma_ref`` is an EMA of the median training residual, used only to
    expose a readable ``confidence = exp(-sigma / sigma_ref)``.
    """

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int = 128,
        sigma_min: float = 0.01,
        sigma_init: float = 0.05,
        detach_features: bool = True,
        sigma_ref_momentum: float = 0.99,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.sigma_min = float(sigma_min)
        self.sigma_init = float(sigma_init)
        self.detach_features = bool(detach_features)
        self.sigma_ref_momentum = float(sigma_ref_momentum)
        if self.sigma_init <= self.sigma_min:
            raise ValueError("confidence_sigma_init must exceed confidence_sigma_min")
        self.anchor_proj = nn.Linear(int(feat_dim), int(hidden_dim))
        self.child_proj = nn.Linear(CHILD_ATTR_DIM + int(extra_dim), int(hidden_dim))
        self.mlp = nn.Sequential(
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, _softplus_inverse(self.sigma_init - self.sigma_min))
        self.register_buffer("sigma_ref", torch.tensor(float(sigma_init)))

    @staticmethod
    def child_attributes(cent, radius, means, scales, opa_logit, sh_dc) -> torch.Tensor:
        """Build the [A, C, CHILD_ATTR_DIM] attribute tensor (caller detaches)."""
        r = radius.clamp_min(1e-6)[:, None]  # [A,1,1]
        return torch.cat(
            [
                torch.log(scales.clamp_min(1e-8) / r),  # [A,C,3]
                opa_logit,  # [A,C,1]
                (means - cent[:, None]) / r,  # [A,C,3]
                sh_dc,  # [A,C,3]
                torch.log(r).expand(-1, means.shape[1], -1),  # [A,C,1]
            ],
            dim=-1,
        )

    def forward(
        self, feat: torch.Tensor, attrs: torch.Tensor, extra: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """feat: [A, F] anchor feature; attrs: [A, C, D]; returns sigma [A, C]."""
        if self.detach_features:
            feat = feat.detach()
            attrs = attrs.detach()
            extra = None if extra is None else extra.detach()
        if extra is not None:
            attrs = torch.cat([attrs, extra], dim=-1)
        h = self.anchor_proj(feat.float())[:, None] + self.child_proj(attrs.float())
        raw = self.mlp(h).squeeze(-1)
        return F.softplus(raw) + self.sigma_min

    @torch.no_grad()
    def update_sigma_ref(self, residual_median: torch.Tensor) -> None:
        if torch.isfinite(residual_median):
            m = self.sigma_ref_momentum
            self.sigma_ref.mul_(m).add_((1.0 - m) * residual_median.to(self.sigma_ref))

    def confidence(self, sigma: torch.Tensor) -> torch.Tensor:
        return torch.exp(-sigma / self.sigma_ref.clamp_min(1e-6))


def render_residual(pred: torch.Tensor, gt: torch.Tensor, grad_weight: float = 0.5) -> torch.Tensor:
    """Per-pixel rendering residual the confidence head is calibrated on.

    ``r = mean_c |pred - gt| + grad_weight * mean_c (|dx pred - dx gt| +
    |dy pred - dy gt|)``, finite differences with replicate padding (border
    difference = 0). The gradient term makes "right colour but blurred"
    regions register as error: a blurred edge loses the GT gradient magnitude
    even where its L1 stays small.

    pred/gt: [..., H, W, 3] in [0, 1]. Returns [..., H, W].
    """
    diff = (pred - gt).abs().mean(dim=-1)
    if grad_weight <= 0:
        return diff

    def _grads(x):
        x = x.movedim(-1, -3)  # [..., 3, H, W]
        gx = x[..., :, 1:] - x[..., :, :-1]
        gy = x[..., 1:, :] - x[..., :-1, :]
        gx = F.pad(gx, (0, 1, 0, 0))  # right border 0
        gy = F.pad(gy, (0, 0, 0, 1))  # bottom border 0
        return gx, gy

    px, py = _grads(pred)
    gx, gy = _grads(gt)
    grad_term = ((px - gx).abs() + (py - gy).abs()).mean(dim=-3)
    return diff + float(grad_weight) * grad_term
