# Modified for GenFusion360. See licenses/.
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils import checkpoint


class Rope3D(nn.Module):
    """Continuous 3D rotary embedding over scene-normalized world XYZ.

    head_dim is split into three per-axis channel groups (x/y get the
    remainder pairs); each group applies standard RoPE with angle
    ``theta = coord * omega``, where omega is a geometric ladder covering
    wavelengths ``[lambda_min, lambda_max]`` in normalized scene units
    (lambda_min ~ anchor voxel, lambda_max ~ scene extent). Positions are
    fixed per forward, so the cos/sin tables are computed once and reused by
    every layer.
    """

    def __init__(self, head_dim: int, lambda_min: float = 0.025, lambda_max: float = 2.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"Rope3D head_dim must be even, got {head_dim}")
        n_pairs = head_dim // 2
        base, rem = divmod(n_pairs, 3)
        counts = [base + (1 if a < rem else 0) for a in range(3)]  # x, y, z
        w_lo = 2.0 * math.pi / float(lambda_max)  # coarsest rotation
        w_hi = 2.0 * math.pi / float(lambda_min)  # finest rotation
        omegas, axes = [], []
        for a, p in enumerate(counts):
            if p == 0:
                continue
            if p == 1:
                w = torch.tensor([math.sqrt(w_lo * w_hi)])
            else:
                w = torch.exp(torch.linspace(math.log(w_lo), math.log(w_hi), p))
            omegas.append(w.float())
            axes.append(torch.full((p,), a, dtype=torch.long))
        self.register_buffer("omega", torch.cat(omegas), persistent=False)
        self.register_buffer("axis_idx", torch.cat(axes), persistent=False)

    def tables(self, xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """xyz ``[..., 3]`` (any float dtype) -> fp32 ``(cos, sin)`` each
        ``[..., head_dim]``. Channel layout matches ``_rope_rotate``'s global
        half-split: pair i = dims ``(i, i + n_pairs)``, both driven by
        ``omega[i]`` on axis ``axis_idx[i]``."""
        theta = xyz.float()[..., self.axis_idx] * self.omega  # [..., P]
        cos, sin = theta.cos(), theta.sin()
        return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)


def _rope_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate [B,H,N,D] features with one [N,D] position table per scene."""
    half = x.shape[-1] // 2
    xr = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    cos, sin = cos[None, None], sin[None, None]
    return x * cos.to(x.dtype) + xr * sin.to(x.dtype)


class _RopeSDPAttention(nn.Module):
    """Apply 3D rotary position embeddings to queries and keys."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q, kv, q_cos, q_sin, k_cos, k_sin):
        B, Nq, _ = q.shape
        Nk = kv.shape[1]
        qh = self.q_proj(q).view(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(kv).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(kv).view(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        qh = _rope_rotate(qh, q_cos, q_sin)
        kh = _rope_rotate(kh, k_cos, k_sin)
        out = Fn.scaled_dot_product_attention(qh, kh, vh, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, Nq, self.dim)
        return self.out_proj(out)


class RopeQueryAttentionBlock(nn.Module):
    """Cross-attend to geometry tokens and optionally mix neighboring anchors."""

    def __init__(self, dim, num_heads):
        super().__init__()
        self.chunk_size = 1024
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.cross_attn = _RopeSDPAttention(dim, num_heads)
        hidden = 4 * dim
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, q, kv, q_cos, q_sin, k_cos, k_sin, local_mixer=None, local_kwargs=None):
        q = q + self.cross_attn(self.q_norm(q), self.kv_norm(kv), q_cos, q_sin, k_cos, k_sin)
        if local_mixer is not None:
            q = local_mixer(q, **local_kwargs)
        if torch.is_grad_enabled():
            q = q + self.ffn(self.ffn_norm(q))
        else:
            q = torch.cat(
                [part + self.ffn(self.ffn_norm(part)) for part in q.split(self.chunk_size, dim=1)], dim=1
            )
        return q


class LocalKNNQueryMixer(nn.Module):
    """Geometry-aware sparse replacement for query self-attention.

    Queries communicate only along a fixed anchor kNN graph.  Attention runs
    in a narrow bottleneck so both compute and saved activations scale as
    ``O(N * K * local_dim)`` instead of ``O(N^2 * dim)``.  Relative XYZ,
    surface-normal agreement and local-radius ratio bias the edge weights.

    ``RopeProjQueryAggregator`` is called one scene at a time, hence the
    leading query batch dimension is intentionally required to be one.
    """

    def __init__(self, dim: int, local_dim: int = 128, num_heads: int = 4, gate_init: float = 0.1):
        super().__init__()
        if local_dim <= 0:
            raise ValueError(f"local_dim must be positive, got {local_dim}")
        if local_dim % num_heads != 0:
            raise ValueError(f"local_dim={local_dim} must be divisible by num_heads={num_heads}")
        self.chunk_size = 1024
        self.local_dim = int(local_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.local_dim // self.num_heads

        self.in_norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, self.local_dim)
        self.local_norm = nn.LayerNorm(self.local_dim)
        self.q_proj = nn.Linear(self.local_dim, self.local_dim)
        self.k_proj = nn.Linear(self.local_dim, self.local_dim)
        self.v_proj = nn.Linear(self.local_dim, self.local_dim)
        edge_hidden = max(16, self.local_dim // 4)
        self.edge_bias = nn.Sequential(
            nn.Linear(5, edge_hidden),
            nn.GELU(),
            nn.Linear(edge_hidden, self.num_heads),
        )
        self.attn_out = nn.Linear(self.local_dim, self.local_dim)
        self.ffn_norm = nn.LayerNorm(self.local_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.local_dim, 4 * self.local_dim),
            nn.GELU(),
            nn.Linear(4 * self.local_dim, self.local_dim),
        )
        self.out_proj = nn.Linear(self.local_dim, dim)
        # A small non-zero gate is preferable for genuine from-scratch
        # training: local communication is active immediately without
        # overwhelming the cross-attention stream.
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, q, xyz, normal, radius, knn_idx, valid):
        """Exact local attention with bounded neighbor-gather memory at inference."""
        if q.shape[0] != 1:
            raise ValueError("Local query fusion expects one scene")
        n = q.shape[1]
        chunk_size = n if torch.is_grad_enabled() else self.chunk_size
        radius = radius.reshape(-1).clamp_min(1e-6)
        valid = valid.reshape(-1).bool()
        h = self.in_proj(self.in_norm(q[0]))
        hn = self.local_norm(h)
        queries = self.q_proj(hn).reshape(n, self.num_heads, self.head_dim)
        keys = self.k_proj(hn).reshape(n, self.num_heads, self.head_dim)
        values = self.v_proj(hn).reshape(n, self.num_heads, self.head_dim)
        output = torch.empty_like(q)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            ids = knn_idx[start:end].long()
            rel = (xyz[ids] - xyz[start:end, None]) / radius[start:end, None, None]
            normal_dot = (normal[start:end, None] * normal[ids]).sum(-1, keepdim=True)
            log_ratio = torch.log(radius[ids] / radius[start:end, None]).unsqueeze(-1)
            edge = torch.cat([rel, normal_dot, log_ratio], -1).to(hn.dtype)
            score = (queries[start:end, None] * keys[ids]).sum(-1) * self.head_dim**-0.5
            score = score + self.edge_bias(edge)
            neighbor_valid = valid[ids]
            weight = torch.softmax(score.masked_fill(~neighbor_valid[..., None], -1e4), dim=1)
            weight = weight * neighbor_valid[..., None].to(weight.dtype)
            weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-6)
            msg = (weight[..., None] * values[ids]).sum(1).reshape(end - start, self.local_dim)
            chunk = h[start:end] + self.attn_out(msg) * valid[start:end, None].to(msg.dtype)
            chunk = chunk + self.ffn(self.ffn_norm(chunk)) * valid[start:end, None].to(chunk.dtype)
            delta = self.out_proj(chunk) * valid[start:end, None].to(chunk.dtype)
            output[0, start:end] = q[0, start:end] + self.gate.to(delta.dtype) * delta
        return output


class RopeProjQueryAggregator(nn.Module):
    """Projective anchor features query the DVLT tokens at every layer.

    Every second block mixes anchors using the next serialized neighborhood
    graph. The three local layers share the same 3D locations and validity mask.
    """

    def __init__(self, dim=640, heads=16, layers=6, neighbors=16):
        super().__init__()
        self.q_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.kv_in = nn.Linear(dim, dim)
        self.rope = Rope3D(dim // heads)
        self.local_k = neighbors
        self.blocks = nn.ModuleList([RopeQueryAttentionBlock(dim, heads) for _ in range(layers)])
        self.local_mixers = nn.ModuleDict({str(i): LocalKNNQueryMixer(dim) for i in range(1, layers, 2)})
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(
        self, q_feat, q_xyz, kv_feat, kv_xyz, *, local_xyz, local_normal, local_radius, knn_idx, valid
    ):
        if knn_idx.ndim != 3 or knn_idx.shape[1:] != (len(q_feat), self.local_k):
            raise ValueError(f"Expected [orders, {len(q_feat)}, {self.local_k}] neighbor indices")
        q_cos, q_sin = self.rope.tables(q_xyz)
        k_cos, k_sin = self.rope.tables(kv_xyz)
        q = self.q_in(q_feat)[None]
        kv = self.kv_in(kv_feat)[None]
        for i, block in enumerate(self.blocks):
            mixer, local = None, None
            if str(i) in self.local_mixers:
                mixer = self.local_mixers[str(i)]
                graph = knn_idx[(i // 2) % len(knn_idx)]
                local = dict(
                    xyz=local_xyz, normal=local_normal, radius=local_radius, valid=valid, knn_idx=graph
                )
            args = (q, kv, q_cos, q_sin, k_cos, k_sin, mixer, local)
            if torch.is_grad_enabled():
                q = checkpoint.checkpoint(block, *args, use_reentrant=False)
            else:
                q = block(*args)
        return self.out(q[0])
