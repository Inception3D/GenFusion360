# Modified for GenFusion360. See licenses/.
"""MVWan LoRA with explicitly trainable new conditioning and adapter checkpoints."""

import json
import math

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Keep pretrained state keys; compute the low-rank residual under autocast."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.weight = base.weight
        self.bias = base.bias
        self.in_features, self.out_features = base.in_features, base.out_features
        self.scaling = float(alpha) / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return (
            F.linear(x, self.weight, self.bias)
            + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        )


def configure_lora(model, config):
    if hasattr(model, "lora_config"):
        raise ValueError("LoRA is already configured")
    rank, alpha = int(config["rank"]), float(config.get("alpha", config["rank"]))
    if rank <= 0 or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    model.requires_grad_(False)
    targets = []
    # All attention projections (including I2V image K/V) and both MLP matrices.
    for name, module in list(model.dit.blocks.named_modules()):
        if isinstance(module, nn.Linear):
            parent_name, _, child = name.rpartition(".")
            model.dit.blocks.get_submodule(parent_name)._modules[child] = LoRALinear(module, rank, alpha)
            targets.append("dit.blocks." + name)
    if not targets:
        raise ValueError("No LoRA targets found")
    model.dit.patch_embedding.float().requires_grad_(True)
    model.lora_config = {"rank": rank, "alpha": alpha}
    model.lora_targets = targets
    audit_trainable_coverage(model)


def freeze_pretrained_patch_columns(model):
    """Zero gradients on the first 36 channels. The optimizer uses no weight decay for this group."""
    n = getattr(model, "pretrained_in_channels", None)
    weight = model.dit.patch_embedding.weight
    if not n or n <= 0 or n >= weight.shape[1]:
        raise ValueError(f"cannot freeze pretrained patch columns: base channels {n!r} of {weight.shape[1]}")
    if not weight.requires_grad:
        raise ValueError("patch embedding is not trainable")

    def zero_pretrained_slice(grad):
        grad = grad.clone()
        grad[:, :n] = 0
        return grad

    handle = weight.register_hook(zero_pretrained_slice)
    model.frozen_patch_columns = int(n)
    return handle


def audit_trainable_coverage(model, optimizer=None):
    actual = {n for n, p in model.named_parameters() if p.requires_grad}
    expected = {
        n for n, p in model.named_parameters() if ".lora_" in n or n.startswith("dit.patch_embedding.")
    }
    if actual != expected:
        raise RuntimeError(
            f"LoRA trainable coverage mismatch: missing={expected - actual}, extra={actual - expected}"
        )
    if optimizer is not None:
        params = [p for g in optimizer.param_groups for p in g["params"]]
        if len(params) != len({id(p) for p in params}) or {id(p) for p in params} != {
            id(p) for p in model.parameters() if p.requires_grad
        }:
            raise RuntimeError("Optimizer must contain every trainable parameter exactly once")
    return {
        "config": model.lora_config,
        "targets": model.lora_targets,
        "trainable_names": sorted(actual),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
    }


def checkpoint_config(path):
    if path is None or not str(path).endswith(".safetensors"):
        return None
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
    if metadata.get("mvwan_format") != "lora_v1" or metadata.get("mvwan_text_mode") != "per_view":
        return None
    return json.loads(metadata["lora_config"])


def adapter_state(model):
    audit_trainable_coverage(model)
    # Preserve FP32 small updates, including the new zero-initialized columns.
    return {n: p.detach().float().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad}


def load_adapter(model, state):
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if state.keys() != expected:
        raise ValueError(
            f"Adapter checkpoint coverage mismatch: missing={expected - state.keys()}, extra={state.keys() - expected}"
        )
    model.load_state_dict(state, strict=False)
