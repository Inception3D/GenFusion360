# Modified for GenFusion360. See licenses/Wan-text-encoder.txt.
"""Frozen Wan2.1 UMT5 encoder for optional scene captions."""

import html
import math

import ftfy
import regex as re
import torch
import torch.nn as nn
import torch.nn.functional as F


def clean_prompt(text):
    text = html.unescape(html.unescape(ftfy.fix_text(text)))
    return re.sub(r"\s+", " ", text).strip()


def relative_buckets(length, device):
    """Split 32 bidirectional buckets into exact and logarithmic distances."""
    positions = torch.arange(length, device=device)
    delta = positions[None, :] - positions[:, None]
    distance = delta.abs()
    large = 8 + (torch.log(distance.clamp_min(8).float() / 8) / math.log(128 / 8) * 8).long()
    index = torch.where(distance < 8, distance, large.clamp_max(15))
    return index + (delta > 0).long() * 16


class T5LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return self.weight * x.type_as(self.weight)


class T5Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask, bias):
        batch, length, dim = x.shape
        shape = (batch, length, self.heads, dim // self.heads)
        q, k, v = self.q(x).view(shape), self.k(x).view(shape), self.v(x).view(shape)
        # UMT5 uses unscaled attention logits.
        bias = bias.masked_fill(mask[:, None, None, :] == 0, torch.finfo(x.dtype).min)
        scores = torch.einsum("binc,bjnc->bnij", q, k) + bias
        weights = F.softmax(scores.float(), dim=-1).type_as(scores)
        y = torch.einsum("bnij,bjnc->binc", weights, v)
        return self.o(y.reshape(batch, length, dim))


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class T5FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim, hidden, bias=False), GELU())
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.fc2(self.fc1(x) * self.gate(x))


class T5Block(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.norm1 = T5LayerNorm(dim)
        self.attn = T5Attention(dim, heads)
        self.norm2 = T5LayerNorm(dim)
        self.ffn = T5FeedForward(dim, hidden)
        self.pos_embedding = nn.Module()
        self.pos_embedding.embedding = nn.Embedding(32, heads)

    def forward(self, x, mask, buckets):
        bias = self.pos_embedding.embedding(buckets).permute(2, 0, 1)[None].contiguous()
        x = x + self.attn(self.norm1(x), mask, bias)
        return x + self.ffn(self.norm2(x))


class WanTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(256384, 4096)
        self.blocks = nn.ModuleList([T5Block(4096, 64, 10240) for _ in range(24)])
        self.norm = T5LayerNorm(4096)

    def forward(self, ids, mask):
        x = self.token_embedding(ids)
        buckets = relative_buckets(x.size(1), x.device)
        for block in self.blocks:
            x = block(x, mask, buckets)
        return self.norm(x)
