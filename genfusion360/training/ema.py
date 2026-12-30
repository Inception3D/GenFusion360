# Modified for GenFusion360. See licenses/.
"""FP32 moving average of the trainable adapter parameters, kept on CPU."""

from __future__ import annotations

from typing import Dict, Optional

import torch


class AdapterEMA:
    """EMA of every ``requires_grad`` parameter of ``model``.

    ``every`` > 1 updates on every ``every``-th optimizer step with ``decay ** every``, so the averaging horizon stays
    ~1 / (1 - decay) optimizer steps while the GPU->CPU copy cost drops by ``every``. ``warmup`` applies the usual
    min(decay, (1 + n) / (10 + n)) ramp over the first updates so early checkpoints are not dominated by step 0."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, every: int = 1, warmup: bool = True):
        self.decay, self.every, self.warmup = float(decay), int(every), bool(warmup)
        if not 0.0 < self.decay < 1.0:
            raise ValueError(f"ema.decay must be in (0, 1), got {decay}")
        if self.every < 1:
            raise ValueError(f"ema.every must be >= 1, got {every}")
        self.updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad
        }
        if not self.shadow:
            raise ValueError("model has no trainable parameters to average")

    def current_decay(self) -> float:
        d = self.decay**self.every
        if self.warmup:
            d = min(d, (1.0 + self.updates) / (10.0 + self.updates))
        return d

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> bool:
        """Blend the live weights in after optimizer step ``step`` (1-based); returns whether an update happened."""
        if step % self.every:
            return False
        weight = 1.0 - self.current_decay()
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].lerp_(param.detach().float().cpu(), weight)
        self.updates += 1
        return True

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow.copy()

    def metadata(self) -> dict:
        return {"decay": self.decay, "every": self.every, "warmup": self.warmup, "updates": self.updates}

    def load_state_dict(self, state: Dict[str, torch.Tensor], metadata: Optional[dict] = None) -> None:
        if set(state) != set(self.shadow):
            raise ValueError(
                f"EMA state mismatch: missing={set(self.shadow) - set(state)} extra={set(state) - set(self.shadow)}"
            )
        for name, tensor in state.items():
            self.shadow[name].copy_(tensor.float())
        if metadata:
            self.updates = int(metadata.get("updates", 0))
