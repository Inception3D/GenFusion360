"""A scene caption is shared across views. Cross-attention keeps the view dimension."""

from pathlib import Path

import torch
from safetensors.torch import load_file


def empty_prompt_path(weights, filename):
    """Use the bundled UMT5 token unless the weights directory supplies its own."""
    path = Path(weights) / filename
    return path if path.is_file() else Path(__file__).resolve().parents[2] / "checkpoints" / filename


@torch.inference_mode()
def encode_captions(captions, wan, device, tokenizer=None):
    """Encode each distinct non-empty caption once, before loading the DiT."""
    unique = list(dict.fromkeys(x for x in captions if x))
    if not unique:
        return {}
    from transformers import AutoTokenizer

    from .wan.text_encoder import WanTextEncoder, clean_prompt

    root = Path(wan)
    tokenizer = tokenizer or root / "google" / "umt5-xxl"
    tokens = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
    with torch.device("meta"):
        encoder = WanTextEncoder()
    state = torch.load(
        root / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True, mmap=True
    )
    encoder.load_state_dict(state, strict=True, assign=True)
    del state
    encoder.to(device=device, dtype=torch.bfloat16).eval()
    values = {}
    for prompt in unique:
        x = tokens(
            [clean_prompt(prompt)],
            return_tensors="pt",
            padding="max_length",
            max_length=512,
            truncation=True,
            add_special_tokens=True,
        )
        mask = x.attention_mask.to(device)
        encoded = encoder(x.input_ids.to(device), mask)
        values[prompt] = encoded[0, : int(mask.sum())].to(device="cpu", dtype=torch.bfloat16).contiguous()
    return values


class PerViewText:
    def __init__(
        self, weights, device, captions=None, dropout=0.1, *, image_tokens=257, empty_file="empty.safetensors"
    ):
        token = load_file(empty_prompt_path(weights, empty_file))["empty"]
        if token.shape != (1, 1, 4096):
            raise ValueError("Expected the UMT5 empty-prompt token")
        self.empty = torch.nn.functional.pad(token, (0, 0, 0, 511)).to(device)
        self.image_tokens = image_tokens
        self.captions = captions or {}
        self.dropout = dropout

    def null(self, batch, frames):
        # Only the 14B I2V backbone has a separate image K/V branch.
        null = torch.cat([self.empty[:, : self.image_tokens], self.empty], dim=1)
        return null[:, None].expand(batch, frames, -1, -1)

    def batch(self, samples, *, training=False, condition_dropped=None):
        frames = max(len(s["frames"]) for s in samples)
        context = self.null(len(samples), frames).clone()
        for i, sample in enumerate(samples):
            if condition_dropped is not None and condition_dropped[i]:
                continue
            if training and torch.rand((), device=self.empty.device) < self.dropout:
                continue
            caption = sample.get("caption")
            if caption:
                value = self.captions[caption].to(self.empty)
                context[i, : len(sample["frames"]), self.image_tokens :] = 0
                context[i, : len(sample["frames"]), self.image_tokens : self.image_tokens + len(value)] = (
                    value
                )
        return context
