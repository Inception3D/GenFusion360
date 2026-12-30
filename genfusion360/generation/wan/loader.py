"""Load the original Wan-AI I2V 480P distribution one shard at a time."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .dit import WanModel, precompute_freqs_cis_3d


def load_dit(root, dtype=torch.bfloat16):
    root = Path(root)
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Expected Wan2.1-I2V-14B-480P at {root}. Missing {index.name}")
    with torch.device("meta"):
        net = WanModel(
            dim=5120,
            in_dim=36,
            ffn_dim=13824,
            out_dim=16,
            text_dim=4096,
            freq_dim=256,
            eps=1e-6,
            patch_size=(1, 2, 2),
            num_heads=40,
            num_layers=40,
        )
    net.freqs = precompute_freqs_cis_3d(128)
    state = {}
    for name in sorted(set(json.loads(index.read_text())["weight_map"].values())):
        if Path(name).name != name:
            raise ValueError(f"Invalid shard path {name!r}")
        with safe_open(root / name, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                # Neither the CLIP model nor its standalone projection is used.
                if not key.startswith("img_emb."):
                    state[key] = handle.get_tensor(key).to(dtype=dtype)
    net.load_state_dict(state, strict=True, assign=True)
    return net


def vae_state(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    state = state.get("model_state", state)
    # The temporal up/downsamplers are bypassed for every independent first frame.
    return {k.removeprefix("model."): v for k, v in state.items() if ".time_conv." not in k}
