# Modified for GenFusion360. See licenses/.
"""Spatial and texture-aware sampling of voxel representatives."""

import math
from typing import Optional

import torch


def _spread_morton_bits(value: torch.Tensor) -> torch.Tensor:
    """Spread 21 coordinate bits for a 3-D Morton/Z-order code."""
    value = value.to(torch.int64) & 2097151
    value = (value | value << 32) & 8725724278095871
    value = (value | value << 16) & 8725728556220671
    value = (value | value << 8) & 1157144660301377551
    value = (value | value << 4) & 1207822528635744451
    return (value | value << 2) & 1317624576693539401


def _morton_code(grid_coord: torch.Tensor, transpose: bool = False):
    """PTv3-style Z-order code; transposed order swaps x/y."""
    if transpose:
        grid_coord = grid_coord[:, [1, 0, 2]]
    x, y, z = grid_coord.unbind(dim=1)
    return _spread_morton_bits(x) << 2 | _spread_morton_bits(y) << 1 | _spread_morton_bits(z)


def _farthest_point_sample(
    xyz: torch.Tensor,
    n_samples: int,
    cap: int = 16384,
    chunk: int = 64,
    score_weight: Optional[torch.Tensor] = None,
):
    """Greedy farthest-point sampling with a deterministic candidate cap.

    Each pass selects the highest-scoring chunk under the current distance
    to the selected points. A camera weight can favor nearby candidates.
    """
    M = xyz.shape[0]
    device = xyz.device
    if M == 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    if M > cap:
        step = math.ceil(M / cap)
        cand_idx = torch.arange(0, M, step, device=device)[:cap]
    else:
        cand_idx = torch.arange(M, device=device)
    pts = xyz[cand_idx].float()
    m = pts.shape[0]
    k = min(int(n_samples), m)
    if k <= 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    w = None if score_weight is None else score_weight[cand_idx].float()
    dist = torch.cdist(pts[:1], pts)[0]  # start at 0 (deterministic)
    dist[0] = float("-inf")  # selected points never re-picked
    parts = [torch.zeros(1, dtype=torch.long, device=device)]
    n_left = k - 1
    while n_left > 0:
        c = min(chunk, n_left)
        idx = torch.topk(dist if w is None else dist * w, c).indices
        parts.append(idx)
        dist[idx] = float("-inf")
        d = torch.cdist(pts[idx], pts).min(dim=0).values
        dist = torch.minimum(dist, d)
        n_left -= c
    return cand_idx[torch.cat(parts)]


def _texture_hybrid_farthest_point_sample(
    xyz: torch.Tensor,
    importance: torch.Tensor,
    n_samples: int,
    *,
    coverage_fraction: float,
    importance_gamma: float,
    importance_floor: float,
    cap: int,
    chunk: int = 64,
    score_weight: Optional[torch.Tensor] = None,
):
    """Deterministic fixed-budget coverage + texture-weighted FPS.

    Candidate admission deliberately matches :func:`_farthest_point_sample`:
    when the occupied-voxel set exceeds ``cap``, use the same deterministic
    stride.  The first ``coverage_fraction`` of the budget is ordinary spatial
    FPS.  Remaining slots maximize

    ``nearest_selected_distance * (importance_floor + importance) ** gamma``.

    ``score_weight`` ``[M]`` (optional) multiplies the scores of BOTH phases
    (camera-distance-aware sampling passes 1 / nearest-camera distance).

    """
    M = int(xyz.shape[0])
    device = xyz.device
    if M == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty
    if M > cap:
        step = math.ceil(M / cap)
        cand_idx = torch.arange(0, M, step, device=device)[:cap]
    else:
        cand_idx = torch.arange(M, device=device)
    pts = xyz[cand_idx].float()
    imp = importance[cand_idx].float().nan_to_num(0.0).clamp(0.0, 1.0)
    m = int(pts.shape[0])
    k = min(int(n_samples), m)
    if k <= 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty
    coverage_k = min(k, max(1, int(round(k * float(coverage_fraction)))))
    weight = (float(importance_floor) + imp).pow(float(importance_gamma))
    cover_weight = None
    if score_weight is not None:
        cover_weight = score_weight[cand_idx].float()
        weight = weight * cover_weight
    dist = torch.cdist(pts[:1], pts)[0]
    dist[0] = float("-inf")
    parts = [torch.zeros(1, dtype=torch.long, device=device)]
    n_selected = 1
    while n_selected < k:
        in_coverage = n_selected < coverage_k
        phase_left = coverage_k - n_selected if in_coverage else k - n_selected
        c = min(chunk, phase_left)
        if in_coverage:
            score = dist if cover_weight is None else dist * cover_weight
        else:
            score = dist * weight
        idx = torch.topk(score, c).indices
        parts.append(idx)
        dist[idx] = float("-inf")
        d = torch.cdist(pts[idx], pts).min(dim=0).values
        dist = torch.minimum(dist, d)
        n_selected += c
    return cand_idx[torch.cat(parts)]
