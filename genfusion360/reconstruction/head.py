# Modified for GenFusion360. See licenses/.
"""The paper Gaussian decoder with a frozen DVLT backbone, projective attention and source-window children."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from genfusion360.reconstruction.confidence import GaussianConfidenceHead, render_residual
from genfusion360.reconstruction.dpt import DVLTQueryDPT
from genfusion360.reconstruction.equirect import equirect_to_faces
from genfusion360.reconstruction.frustum import calculate_unprojected_mask
from genfusion360.reconstruction.view_cameras import ViewCameras, camera_models

from .aggregation import RopeProjQueryAggregator
from .rasterization import GaussianSplatRenderer
from .sampling import (
    _farthest_point_sample,
    _morton_code,
    _texture_hybrid_farthest_point_sample,
)


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-06), 1.0 - 1e-06)
    return math.log(p / (1.0 - p))


def _scene_frame(xyz: torch.Tensor, min_scale: float):
    """(c0, scale) normalisation frame for a world-point cloud ``[M, 3]``."""
    c0 = xyz.mean(dim=0)
    extent = (xyz.max(dim=0).values - xyz.min(dim=0).values).norm()
    scale = extent.clamp_min(min_scale)
    return (c0.detach(), scale.detach())


def _tangent_frame(normal: torch.Tensor) -> torch.Tensor:
    """Right-handed frame with columns [u, v, n]; ``normal`` ``[..., 3]``."""
    n = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    ref_z = torch.tensor([0.0, 0.0, 1.0], device=n.device, dtype=n.dtype)
    ref_y = torch.tensor([0.0, 1.0, 0.0], device=n.device, dtype=n.dtype)
    use_y = n[..., 2].abs() > 0.9
    ref = torch.where(use_y[..., None], ref_y, ref_z)
    u = torch.cross(ref, n, dim=-1)
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    v = torch.cross(n, u, dim=-1)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    return torch.stack([u, v, n], dim=-1)


class ProjectiveViewFusion(nn.Module):
    """One candidate per view. Weight projected keys by visibility, content and relative pose."""

    REL_DIM = 9

    def __init__(
        self, feat_dim: int, content_dim: int = 128, edge_hidden: int = 64, prior_eps: float = 0.0001
    ):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.content_dim = int(content_dim)
        self.prior_eps = float(prior_eps)
        self.k_proj = nn.Linear(self.feat_dim, self.content_dim)
        self.q_proj = nn.Linear(self.content_dim, self.content_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(self.REL_DIM, edge_hidden), nn.GELU(), nn.Linear(edge_hidden, 1)
        )
        self.dir_to_value = nn.Linear(3, self.feat_dim)
        nn.init.zeros_(self.k_proj.weight)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.zeros_(self.edge_mlp[-1].bias)
        nn.init.zeros_(self.dir_to_value.weight)
        nn.init.zeros_(self.dir_to_value.bias)

    def k_map(self, feat_map: torch.Tensor) -> torch.Tensor:
        """``[S, feat_dim, gh, gw]`` -> ``[S, content_dim, gh, gw]`` (1x1 conv)."""
        return F.conv2d(feat_map, self.k_proj.weight[:, :, None, None], self.k_proj.bias)

    @staticmethod
    def local_view_dir(view_dir: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
        """``view_dir [S,A,3]`` (anchor -> camera, unit), ``normal [A,3]`` ->
        components in the gravity-aligned tangent frame ``[S,A,3]`` = (u, v, n)
        with u = up x n (horizontal, along the surface), v = n x u. Falls back
        to ``_tangent_frame`` where n is (anti)parallel to gravity."""
        n = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        up = torch.tensor([0.0, -1.0, 0.0], device=n.device, dtype=n.dtype)
        u = torch.cross(up.expand_as(n), n, dim=-1)
        un = u.norm(dim=-1, keepdim=True)
        u_fb = _tangent_frame(n)[..., 0]
        u = torch.where(un > 0.001, u / un.clamp_min(1e-08), u_fb)
        v = torch.cross(n, u, dim=-1)
        frame = torch.stack([u, v, n], dim=-1)
        return torch.einsum("sai,aij->saj", view_dir, frame)

    def weights(self, k_win, w_vis, rel_win):
        """Compute soft attention across source views for each 3D query."""
        S, A, J, d = k_win.shape
        k = k_win
        wsum = w_vis.sum(dim=0, keepdim=True)
        k_c = k[:, :, J // 2]
        mean_k = torch.einsum("sa,sad->ad", w_vis, k_c) / wsum.clamp_min(1e-06).transpose(0, 1)
        q = self.q_proj(mean_k)
        content = (q[None, :, None] * k).sum(-1) * d ** (-0.5)
        edge = self.edge_mlp(rel_win.to(k.dtype))[..., 0]
        prior = torch.log(w_vis + self.prior_eps)
        logits = prior[..., None] + content + edge
        return torch.softmax(logits.squeeze(-1), dim=0)

    def combine(
        self, samp: torch.Tensor, attn: torch.Tensor, w_vis: torch.Tensor, dir_local: torch.Tensor
    ) -> torch.Tensor:
        """``samp [S,A,C]`` values (sampled at the corrected pixels), ``attn
        [S,A]`` -> fused ``[A,C]``. ``samp`` is touched by ONE op (the einsum):
        every extra consumer of a [S,A,C] tensor costs a full-size gradient
        buffer in backward."""
        Cf = self.feat_dim
        fused = torch.einsum("sa,sac->ac", attn, samp)
        dir_mean = (attn[..., None] * dir_local.to(samp.dtype)).sum(0)
        fused = torch.cat([fused[..., :Cf] + self.dir_to_value(dir_mean), fused[..., Cf:]], dim=-1)
        wsum = w_vis.sum(dim=0, keepdim=True)
        return fused * (wsum.transpose(0, 1) > 0).to(fused.dtype)


class GaussianDecoder(nn.Module):
    """Decode ``children`` surfel Gaussians per anchor as bounded residuals over
    a GT-tangent-plane surfel init. Zero-initialised head so training starts at
    the clean surfel prior and only *refines* it.
    """

    BASE_PER_CHILD = 3 + 3 + 4 + 1 + 3

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        children: int,
        nums_sh: int = 1,
        trunk_layers: int = 2,
    ):
        super().__init__()
        self.n_children = int(children)
        self.nums_sh = int(nums_sh)
        self.rest_dim = (self.nums_sh - 1) * 3
        self.PER_CHILD = self.BASE_PER_CHILD + self.rest_dim
        n = max(1, int(trunk_layers))
        trunk = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
        for _ in range(n - 1):
            trunk += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        self.trunk = nn.Sequential(*trunk)
        self.head = nn.Linear(hidden_dim, self.n_children * self.PER_CHILD)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, feat: torch.Tensor):
        h = self.trunk(feat)
        raw = self.head(h).reshape(feat.shape[0], self.n_children, self.PER_CHILD)
        dxyz = raw[..., 0:3]
        dlog_scale = raw[..., 3:6]
        dquat_raw = raw[..., 6:10]
        opa = raw[..., 10:11]
        drgb = raw[..., 11:14]
        rest_sh = raw[..., 14 : 14 + self.rest_dim] if self.rest_dim > 0 else None
        return (dxyz, dlog_scale, dquat_raw, opa, drgb, rest_sh)


class GaussianHead(nn.Module):
    """Pool frozen geometry features at 3D anchors and decode four Gaussians per slot."""

    def __init__(
        self,
        anchor_budget=262144,
        *,
        sampling="texture_hybrid",
        camera_voxel_px=0.0,
        pano_only=True,
        grid_voxel_mult=16.0,
        certify=False,
        face_size=256,
        chunk_size=1024,
        knn_chunk=512,
    ):
        super().__init__()
        self.anchor_budget = anchor_budget
        self.fps_cap = max(262144, anchor_budget)
        if sampling not in {"texture_hybrid", "spatial_fps"}:
            raise ValueError("Unknown anchor sampling strategy")
        self.anchor_sampling = sampling
        self.anchor_camdist_voxel_px = camera_voxel_px
        self.anchor_camdist_fps = camera_voxel_px > 0
        self.anchor_camdist_pano_only = pano_only
        self.anchor_knn_grid_voxel_mult = grid_voxel_mult
        self.anchor_knn_grid_certify = certify
        self.anchor_knn_grid_cell_cap = 64
        self.anchor_knn_chunk = knn_chunk
        self.anchor_serialized_patch_size = 1024
        self.anchor_voxel = 0.007
        self.anchor_outlier_quantile = 0.999
        self.anchor_outlier_multiplier = 2.0
        self.anchor_outlier_min_cutoff = 3.0
        self.anchor_texture_coverage_fraction = 0.5
        self.anchor_texture_importance_floor = 0.05
        self.anchor_texture_importance_gamma = 1.0
        self.anchor_texture_window = 9
        self.agg_local_k = 16
        self.proj_occ_tol = 0.08
        self.dvlt_patch = 14
        self.dvlt_token_dim = 768
        self.dense_query_channels = 128
        self.anchor_patch_window = 4
        self.anchor_patch_extent = 1.5
        self.anchor_patch_dim = 32
        self.anchor_patch_out = 128
        self.child_window_offset_mult = 1.0
        self.child_window_depth_mult = 2.0
        self.n_children = 4
        self.nums_sh = 4
        self.init_opacity = 0.5
        self.free_scale_init_mult = 0.25
        self.scale_logspan = 2.0
        self.scale_max_mult = 2.5
        self.scale_safety_max = 0.1
        self.aniso_ratio_max = 6.0
        self.rgb_residual_scale = 1.0
        self.confidence_residual_grad_weight = 0.5
        self.confidence_alpha_thresh = 0.5
        self.pano_covis_mask = True
        self.proj_view_fusion = ProjectiveViewFusion(self.dense_query_channels)
        self.aggregator = RopeProjQueryAggregator(neighbors=self.agg_local_k)
        self.chunk_size = chunk_size
        for layer in (*self.aggregator.blocks, *self.aggregator.local_mixers.values()):
            layer.chunk_size = chunk_size
        dec_in = 640 + 3 + self.anchor_patch_out
        self.decoder = GaussianDecoder(in_dim=dec_in, hidden_dim=640, children=4, nums_sh=4, trunk_layers=4)
        self.confidence_head = GaussianConfidenceHead(
            feat_dim=dec_in,
            hidden_dim=128,
            sigma_min=0.01,
            sigma_init=0.05,
            detach_features=True,
            sigma_ref_momentum=0.99,
        )
        self.gs_renderer = GaussianSplatRenderer(face_size)
        self.dense_query_head = DVLTQueryDPT()
        self.dense_query_in = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 640))
        self.dvlt_kv_in = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 640))
        self.anchor_patch_reduce = nn.Conv2d(128, 32, 1)
        self.anchor_patch_norm = nn.LayerNorm(16 * 32)
        self.anchor_patch_embed = nn.Linear(16 * 35, 128)

    def _estimate_normals(
        self, pts: torch.Tensor, vmask: torch.Tensor, cam_c: torch.Tensor, wrap: bool = True
    ) -> torch.Tensor:
        """Per-pixel surface normal from image-grid neighbour cross-products.

        pts ``[S, H, W, 3]`` (world), vmask ``[S, H, W]`` bool, cam_c ``[S, 3]``.
        ``wrap=True`` (pano): horizontal wraps (roll along W); ``wrap=False``
        (pinhole): horizontal is clamped at the image border like the vertical
        axis. Where the cross product is degenerate or a neighbour is invalid,
        fall back to the view-facing normal (still a valid surfel orientation).
        """
        S, H, W, _ = pts.shape
        if torch.is_tensor(wrap) and wrap.numel() > 1:
            return torch.cat(
                [
                    self._estimate_normals(pts[i : i + 1], vmask[i : i + 1], cam_c[i : i + 1], bool(wrap[i]))
                    for i in range(S)
                ],
                dim=0,
            )
        if wrap:
            du = torch.roll(pts, -1, dims=2) - torch.roll(pts, 1, dims=2)
            du_ok = torch.roll(vmask, -1, dims=2) & torch.roll(vmask, 1, dims=2)
        else:
            lf = torch.cat([pts[:, :, :1], pts[:, :, :-1]], dim=2)
            rt = torch.cat([pts[:, :, 1:], pts[:, :, -1:]], dim=2)
            du = rt - lf
            lf_ok = torch.cat([vmask[:, :, :1], vmask[:, :, :-1]], dim=2)
            rt_ok = torch.cat([vmask[:, :, 1:], vmask[:, :, -1:]], dim=2)
            du_ok = lf_ok & rt_ok
        up = torch.cat([pts[:, :1], pts[:, :-1]], dim=1)
        dn = torch.cat([pts[:, 1:], pts[:, -1:]], dim=1)
        dv = dn - up
        up_ok = torch.cat([vmask[:, :1], vmask[:, :-1]], dim=1)
        dn_ok = torch.cat([vmask[:, 1:], vmask[:, -1:]], dim=1)
        dv_ok = up_ok & dn_ok
        n = torch.cross(du, dv, dim=-1)
        nrm = n.norm(dim=-1, keepdim=True)
        view_dir = cam_c[:, None, None, :] - pts
        view_dir = view_dir / view_dir.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        good = du_ok & dv_ok & (nrm.squeeze(-1) > 1e-09)
        n_unit = n / nrm.clamp_min(1e-09)
        flip = (n_unit * view_dir).sum(dim=-1, keepdim=True) < 0
        n_unit = torch.where(flip, -n_unit, n_unit)
        normal = torch.where(good[..., None], n_unit, view_dir)
        return normal

    def _filter_anchor_candidate_mask(self, pts: torch.Tensor, vmask: torch.Tensor, cam_c: torch.Tensor):
        """Retain points near at least one observed camera, including those far from their source."""
        original = vmask.bool()
        if original.sum() < 8:
            return original
        with torch.no_grad():
            nearest = self._nearest_cam_dist(pts.float(), cam_c.float())
            values = nearest[original]
            reference = torch.quantile(values, self.anchor_outlier_quantile)
            cutoff = torch.maximum(
                reference * self.anchor_outlier_multiplier,
                reference.new_tensor(self.anchor_outlier_min_cutoff),
            )
            filtered = original & torch.isfinite(nearest) & (nearest <= cutoff)
        return filtered if filtered.sum() >= 8 else original

    def _texture_importance_map(self, col: torch.Tensor, vmask: torch.Tensor, equirect: bool) -> torch.Tensor:
        """Multi-scale RGB-gradient energy in ``[0,1]`` for each source pixel.

        ``col`` is ``[S,H,W,3]`` in ``[0,1]``. Horizontal derivatives wrap for
        ERP, while vertical derivatives are clamped. A local RMS window spreads
        edge evidence over the textured region instead of allocating anchors
        only on one-pixel contours. Scores are robustly normalized per view.
        """
        if torch.is_tensor(equirect) and equirect.numel() > 1:
            return torch.cat(
                [
                    self._texture_importance_map(col[i : i + 1], vmask[i : i + 1], bool(equirect[i]))
                    for i in range(col.shape[0])
                ],
                dim=0,
            )
        rgb = col.float().permute(0, 3, 1, 2)
        vm = vmask.bool()
        S, _, H, W = rgb.shape
        if equirect:
            dx = 0.5 * (torch.roll(rgb, -1, dims=-1) - torch.roll(rgb, 1, dims=-1))
            dx_ok = torch.roll(vm, -1, dims=-1) & torch.roll(vm, 1, dims=-1)
        else:
            left = torch.cat([rgb[..., :1], rgb[..., :-1]], dim=-1)
            right = torch.cat([rgb[..., 1:], rgb[..., -1:]], dim=-1)
            dx = 0.5 * (right - left)
            vm_left = torch.cat([vm[..., :1], vm[..., :-1]], dim=-1)
            vm_right = torch.cat([vm[..., 1:], vm[..., -1:]], dim=-1)
            dx_ok = vm_left & vm_right
        up = torch.cat([rgb[:, :, :1], rgb[:, :, :-1]], dim=-2)
        down = torch.cat([rgb[:, :, 1:], rgb[:, :, -1:]], dim=-2)
        dy = 0.5 * (down - up)
        vm_up = torch.cat([vm[:, :1], vm[:, :-1]], dim=-2)
        vm_down = torch.cat([vm[:, 1:], vm[:, -1:]], dim=-2)
        dy_ok = vm_up & vm_down
        grad2 = (dx.square() + dy.square()).mean(dim=1, keepdim=True)
        grad_ok = dx_ok & dy_ok & vm
        grad2 = grad2 * grad_ok[:, None].to(grad2.dtype)
        k = self.anchor_texture_window
        local = F.avg_pool2d(grad2, kernel_size=k, stride=1, padding=k // 2)
        k_wide = 2 * k + 1
        wide = F.avg_pool2d(grad2, kernel_size=k_wide, stride=1, padding=k_wide // 2)
        energy = torch.sqrt(0.65 * local + 0.35 * wide + 1e-12)[:, 0]
        score = torch.zeros_like(energy)
        for s in range(S):
            vals = energy[s][vm[s]]
            if vals.numel() == 0:
                continue
            scale = torch.quantile(vals, 0.95).clamp_min(1e-06)
            score[s] = (energy[s] / scale).clamp(0.0, 1.0)
        return score * vm.to(score.dtype)

    def _exact_anchor_knn(
        self, points: torch.Tensor, k: int, query_indices: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact global KNN, chunked to bound the pairwise-distance buffer."""
        if query_indices is None:
            query_indices = torch.arange(points.shape[0], device=points.device, dtype=torch.long)
        value_chunks = []
        index_chunks = []
        for start in range(0, query_indices.numel(), self.anchor_knn_chunk):
            rows = query_indices[start : start + self.anchor_knn_chunk]
            distance = torch.cdist(points[rows], points)
            local_rows = torch.arange(rows.numel(), device=points.device)
            distance[local_rows, rows] = float("inf")
            values, indices = distance.topk(k, largest=False, sorted=False, dim=1)
            value_chunks.append(values)
            index_chunks.append(indices)
        return (torch.cat(value_chunks), torch.cat(index_chunks))

    def _grid_anchor_distances(self, points, k):
        """Find four local neighbors for scale estimation. Use a global search for underfilled cells."""
        count = points.shape[0]
        lo = points.amin(dim=0)
        extent = points.amax(dim=0) - lo
        cell_size = points.new_tensor(self.anchor_voxel * self.anchor_knn_grid_voxel_mult)
        dims = torch.floor(extent / cell_size).to(torch.int64) + 1
        coords = torch.floor((points - lo) / cell_size).to(torch.int64)
        coords = torch.minimum(coords, dims - 1)
        keys = (coords[:, 0] * dims[1] + coords[:, 1]) * dims[2] + coords[:, 2]
        order = keys.argsort()
        sorted_keys = keys[order]
        unique_keys, counts = torch.unique_consecutive(sorted_keys, return_counts=True)
        starts = counts.cumsum(0) - counts
        cell_rows = torch.repeat_interleave(torch.arange(unique_keys.numel(), device=points.device), counts)
        slots = torch.arange(count, device=points.device) - torch.repeat_interleave(starts, counts)
        sentinel = count
        max_cell_count = int(counts.max().item())
        if max_cell_count > 1024:
            return self._exact_anchor_knn(points, k)[0]
        cell_cap = max(self.anchor_knn_grid_cell_cap, max_cell_count)
        table = torch.full(
            (unique_keys.numel() + 1, cell_cap), sentinel, device=points.device, dtype=torch.long
        )
        kept = slots < cell_cap
        table[cell_rows[kept], slots[kept]] = order[kept]
        axis = torch.arange(-1, 2, device=points.device, dtype=torch.int64)
        offsets = torch.cartesian_prod(axis, axis, axis)
        padded_points = torch.cat([points, points.new_zeros(1, 3)])
        all_values = []
        for start in range(0, count, self.anchor_knn_chunk):
            stop = min(start + self.anchor_knn_chunk, count)
            query_coords = coords[start:stop]
            neighbour_coords = query_coords[:, None] + offsets[None]
            valid_cell = ((neighbour_coords >= 0) & (neighbour_coords < dims[None, None])).all(dim=-1)
            neighbour_keys = (neighbour_coords[..., 0] * dims[1] + neighbour_coords[..., 1]) * dims[
                2
            ] + neighbour_coords[..., 2]
            cell_idx = torch.searchsorted(unique_keys, neighbour_keys)
            search_idx = cell_idx.clamp_max(unique_keys.numel() - 1)
            found = (
                valid_cell & (cell_idx < unique_keys.numel()) & (unique_keys[search_idx] == neighbour_keys)
            )
            cell_idx = torch.where(found, cell_idx, unique_keys.numel())
            candidate_idx = table[cell_idx].flatten(1)
            query = points[start:stop]
            delta = padded_points[candidate_idx] - query[:, None]
            distance_sq = delta.square().sum(dim=-1)
            distance_sq.masked_fill_(candidate_idx == sentinel, torch.inf)
            global_rows = torch.arange(start, stop, device=points.device, dtype=torch.long)
            distance_sq.masked_fill_(candidate_idx == global_rows[:, None], torch.inf)
            values_sq, _ = distance_sq.topk(k, largest=False, sorted=False, dim=1)
            missing = ~values_sq.isfinite().all(dim=1)
            if self.anchor_knn_grid_certify:
                uncertain = ~missing & (values_sq.amax(dim=1) >= cell_size.square())
                missing = missing | uncertain
            if missing.any():
                fallback_rows = global_rows[missing]
                exact_values, _ = self._exact_anchor_knn(points, k, query_indices=fallback_rows)
                values_sq[missing] = exact_values.square()
            all_values.append(values_sq.clamp_min_(0.0).sqrt_())
        return torch.cat(all_values)

    def _serialized_anchor_knn(self, points: torch.Tensor, k: int) -> torch.Tensor:
        """PTv3-inspired serialized local graphs without global KNN.

        Anchors are quantized at the existing anchor-voxel scale and sorted by
        Z and transposed-Z Morton codes. For each order, both regular and
        half-patch-shifted groupings are used. Within a patch we retain the
        geometrically closest ``k`` anchors. Successive local-attention layers
        consume successive graphs, which provides PTv3-style patch interaction
        without constructing the O(N²) Euclidean graph.
        """
        count = points.shape[0]
        patch = min(self.anchor_serialized_patch_size, count)
        if count % patch != 0:
            return self._exact_anchor_knn(points, k)[1][None]
        grid = torch.floor((points - points.amin(dim=0)) / float(self.anchor_voxel)).to(torch.int64)
        if int(grid.max().item()).bit_length() > 21:
            return self._exact_anchor_knn(points, k)[1][None]
        graph_indices = []
        for transpose in (False, True):
            base_order = _morton_code(grid, transpose=transpose).argsort()
            for shift in (0, patch // 2):
                order = base_order if shift == 0 else torch.roll(base_order, shifts=-shift, dims=0)
                patches = order.reshape(-1, patch)
                patch_points = points[patches]
                distance = torch.cdist(patch_points, patch_points)
                diagonal = torch.arange(patch, device=points.device)
                distance[:, diagonal, diagonal] = float("inf")
                _, local_indices = distance.topk(k, largest=False, sorted=False, dim=2)
                neighbours = torch.gather(patches[:, None, :].expand(-1, patch, -1), 2, local_indices)
                indices_by_anchor = torch.empty(count, k, device=points.device, dtype=torch.long)
                flat_order = patches.flatten()
                indices_by_anchor[flat_order] = neighbours.flatten(0, 1)
                graph_indices.append(indices_by_anchor)
        return torch.stack(graph_indices)

    @staticmethod
    def _nearest_cam_dist(xyz: torch.Tensor, cams: torch.Tensor) -> torch.Tensor:
        """``[M]`` distance from each point to its nearest camera centre."""
        cams = cams.to(xyz.dtype)
        d = (xyz - cams[0]).norm(dim=-1)
        for i in range(1, cams.shape[0]):
            d = torch.minimum(d, (xyz - cams[i]).norm(dim=-1))
        return d

    def _voxel_fps_anchors(self, m, nrm, confidence, importance, camdist_cams, px_angle):
        """Fuse points into voxels, then sample a fixed-size set of 3D anchors."""
        budget, voxel = self.anchor_budget, self.anchor_voxel
        device = m.device
        camdist_voxel = camdist_cams is not None and self.anchor_camdist_voxel_px > 0
        if camdist_voxel:
            d_cam = self._nearest_cam_dist(m, camdist_cams)
            target = self.anchor_camdist_voxel_px * float(px_angle) * d_cam.clamp_min(1e-06)
            level = torch.round(2.0 * torch.log2(target / voxel)).clamp(-16, 16)
            vsz = (voxel * torch.exp2(level / 2.0)).to(m.dtype)[:, None]
            vox = torch.floor(m / vsz).long()
            _, inv = torch.unique(torch.cat([level.long()[:, None], vox], 1), dim=0, return_inverse=True)
        else:
            vsz = float(voxel)
            vox = torch.floor(m / voxel).long()
            _, inv = torch.unique(vox, dim=0, return_inverse=True)
        K = int(inv.max().item()) + 1
        if camdist_voxel:
            vsz_all = torch.zeros(K, device=device, dtype=m.dtype).scatter_(0, inv, vsz[:, 0])
        center = (vox.to(m.dtype) + 0.5) * vsz
        score = confidence.float() - 0.0001 * (m - center).norm(dim=-1)
        best = torch.full((K,), -torch.inf, device=device, dtype=score.dtype)
        best.scatter_reduce_(0, inv, score, reduce="amax", include_self=True)
        ids = torch.arange(m.shape[0], device=device, dtype=torch.long)
        candidate = torch.where(score >= best[inv], ids, ids.new_full((), m.shape[0]))
        rep = torch.full((K,), m.shape[0], device=device, dtype=torch.long)
        rep.scatter_reduce_(0, inv, candidate, reduce="amin", include_self=True)
        cent_all = m[rep]
        nmean_all = nrm[rep]
        nmean_all = nmean_all / nmean_all.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        fps_weight = None
        if camdist_cams is not None and self.anchor_camdist_fps:
            fps_weight = 1.0 / self._nearest_cam_dist(cent_all, camdist_cams).clamp_min(0.001)
        if importance is not None:
            imp_all = torch.full((K,), -torch.inf, device=device, dtype=torch.float32)
            imp_all.scatter_reduce_(0, inv, importance.float(), reduce="amax", include_self=True)
            imp_all = imp_all.nan_to_num(0.0, neginf=0.0).clamp(0.0, 1.0)
            sel = _texture_hybrid_farthest_point_sample(
                cent_all,
                imp_all,
                budget,
                coverage_fraction=self.anchor_texture_coverage_fraction,
                importance_gamma=self.anchor_texture_importance_gamma,
                importance_floor=self.anchor_texture_importance_floor,
                cap=self.fps_cap,
                score_weight=fps_weight,
            )
        else:
            sel = _farthest_point_sample(cent_all, budget, cap=self.fps_cap, score_weight=fps_weight)
        cent = cent_all[sel]
        normal = nmean_all[sel]
        n_sel = cent.shape[0]
        if n_sel < budget:
            pad = budget - n_sel
            cent = torch.cat([cent, cent[:1].expand(pad, 3)], dim=0)
            normal = torch.cat([normal, normal[:1].expand(pad, 3)], dim=0)
        pad_mask = torch.zeros(budget, dtype=torch.bool, device=device)
        pad_mask[:n_sel] = True
        radius = torch.full((budget, 1), voxel, device=device, dtype=m.dtype)
        if camdist_voxel:
            vsz_sel = vsz_all[sel]
            radius[:n_sel, 0] = vsz_sel
            radius[n_sel:, 0] = vsz_sel[:1]
        else:
            vsz_sel = voxel

        k = self.agg_local_k
        if n_sel > 1:
            kk = min(k, n_sel - 1)
            neighbors = self._serialized_anchor_knn(cent[:n_sel].float(), kk)
            if kk < k:
                neighbors = torch.cat([neighbors, neighbors[:, :, -1:].expand(-1, -1, k - kk)], dim=2)
        else:
            neighbors = torch.zeros(1, n_sel, k, device=device, dtype=torch.long)
        knn = torch.arange(budget, device=device)[None, :, None].expand(len(neighbors), budget, k).clone()
        knn[:, :n_sel] = neighbors
        if n_sel > 5:
            distances = self._grid_anchor_distances(cent[:n_sel].float(), 4)
            spacing = distances.topk(4, largest=False, sorted=False, dim=1).values.mean(dim=1)
            if camdist_voxel:
                sizes = torch.maximum(torch.minimum(0.6 * spacing, 6.0 * vsz_sel), 0.5 * vsz_sel)
            else:
                sizes = (0.6 * spacing).clamp(0.5 * voxel, 6.0 * voxel)
            radius[:n_sel, 0] = sizes.to(radius.dtype)
        source = torch.full((budget,), -1, dtype=torch.long, device=device)
        source[:n_sel] = rep[sel]
        return cent, normal, radius, pad_mask, knn, source

    def _build_anchors(self, pts, col, vmask, cam_c, confidence, equirect, Ks):
        """Return positions, local frames and a pointer back to each representative source pixel."""
        pts = pts.float()
        normal_px = self._estimate_normals(pts, vmask, cam_c.float(), wrap=equirect)
        m = pts[vmask]
        if m.shape[0] < 8:
            raise ValueError("Too few valid points to form a scene. Check the depth and camera scale.")
        nrm = normal_px[vmask]
        conf = confidence.float()[vmask]
        importance = None
        if self.anchor_sampling == "texture_hybrid":
            importance = self._texture_importance_map(col, vmask, equirect=equirect)[vmask]
        equirect = bool(torch.as_tensor(equirect).all())
        camdist_cams, px_angle = (None, 0.0)
        if (
            not isinstance(Ks, ViewCameras)
            and (self.anchor_camdist_voxel_px > 0 or self.anchor_camdist_fps)
            and (equirect or not self.anchor_camdist_pano_only)
        ):
            camdist_cams = cam_c.float()
            if equirect:
                px_angle = 2.0 * math.pi / pts.shape[2]
            elif Ks is not None:
                px_angle = float((1.0 / Ks[:, 0, 0].float()).mean())
            elif self.anchor_camdist_voxel_px > 0:
                raise ValueError("pinhole camdist voxels need Ks")

        cent, normal, radius, active, knn, src = self._voxel_fps_anchors(
            m, nrm, conf, importance, camdist_cams, px_angle
        )
        pixels = torch.nonzero(vmask.reshape(-1), as_tuple=False)[:, 0]
        src_pix = torch.where(src >= 0, pixels[src.clamp_min(0)], src)
        origin, scale = _scene_frame(cent[active], min_scale=max(self.anchor_voxel * 10.0, 0.001))
        return cent, normal, radius, active, origin, scale, knn, src_pix

    def _token_xyz_norm(
        self,
        pts: torch.Tensor,
        vmask: torch.Tensor,
        c0: torch.Tensor,
        scale: torch.Tensor,
    ):
        """Mean world coordinates of the valid pixels in each 14 x 14 token."""
        p = self.dvlt_patch
        xyzf = pts.float()
        vm = vmask.float()
        xyzf = torch.where(vm[..., None] > 0, xyzf, torch.zeros_like(xyzf))
        num = F.avg_pool2d(xyzf.permute(0, 3, 1, 2), p) * (p * p)
        den = F.avg_pool2d(vm[:, None], p) * (p * p)
        tok_xyz = (num / den.clamp_min(1.0)).permute(0, 2, 3, 1)
        tok_xyz = (tok_xyz - c0[None, None, None]) / scale
        return (tok_xyz, den[:, 0] > 0)

    def _anchor_patch_features(
        self,
        dpt: torch.Tensor,
        imgs: torch.Tensor,
        src_pix: torch.Tensor,
        cent: torch.Tensor,
        radius: torch.Tensor,
        poses: torch.Tensor,
        Ks: Optional[torch.Tensor],
        normal: torch.Tensor,
    ):
        """Embedded k x k DPT+RGB window around each anchor's source pixel.

        ``dpt [S,Cd,H,W]`` DPT query map, ``imgs [S,3,H,W]``, ``src_pix [A]``
        flat ``S*H*W`` index (-1 = pad), ``cent [A,3]``, ``radius [A,1]``.
        The source camera determines the window size from the local radius
        and distance to the anchor. Returns a patch embedding and the layout
        of its four child Gaussians. Padding has zero embedding.
        """
        if isinstance(Ks, ViewCameras):
            from .mixed_projection import mixed_anchor_windows

            return mixed_anchor_windows(self, dpt, imgs, src_pix, cent, radius, poses, Ks, normal)
        S, _, H, W = imgs.shape
        A = src_pix.shape[0]
        k = self.anchor_patch_window
        J = k * k
        dev = imgs.device
        maps = torch.cat([self.anchor_patch_reduce(dpt.float()), imgs.float()], 1)
        Cm = maps.shape[1]
        valid = src_pix >= 0
        sp = src_pix.clamp_min(0)
        view = sp // (H * W)
        rem = sp % (H * W)
        py = (rem // W).float()
        px = (rem % W).float()
        with torch.no_grad():
            c2w = poses[view].float()
            rel = cent.float() - c2w[:, :3, 3]
            r = radius.float()[:, 0] * self.anchor_patch_extent
            if Ks is None:
                dist = rel.norm(dim=-1).clamp_min(1e-06)
                lat = ((py + 0.5) / H - 0.5) * math.pi
                half_y = r / dist / (math.pi / H)
                half_x = r / dist / (2.0 * math.pi / W) / torch.cos(lat).clamp_min(0.05)
            else:
                z = torch.einsum("aji,aj->ai", c2w[:, :3, :3], rel)[:, 2].clamp_min(1e-06)
                K = Ks[view].float()
                half_x = r * K[:, 0, 0] / z
                half_y = r * K[:, 1, 1] / z
            half_x = half_x.clamp(0.0, W / 4.0)
            half_y = half_y.clamp(0.0, H / 4.0)
            t = (2.0 * torch.arange(k, device=dev, dtype=torch.float32) + 1.0) / k - 1.0
            ty, tx = torch.meshgrid(t, t, indexing="ij")
            sx = px[:, None] + 0.5 + tx.reshape(1, J) * half_x[:, None]
            sy = py[:, None] + 0.5 + ty.reshape(1, J) * half_y[:, None]
            grid = torch.stack([sx / W * 2.0 - 1.0, sy / H * 2.0 - 1.0], -1)
            grid = self._wrap_grid_x(grid, Ks is None)
        out = maps.new_zeros(A, J, Cm)
        for s in range(S):
            idx = torch.nonzero(valid & (view == s), as_tuple=False)[:, 0]
            if idx.numel() == 0:
                continue
            g = grid[idx].reshape(1, -1, 1, 2)
            samp = F.grid_sample(
                maps[s : s + 1], g, mode="bilinear", align_corners=False, padding_mode="border"
            )
            out = out.index_copy(0, idx, samp[0, :, :, 0].t().reshape(-1, J, Cm))
        Cd = self.anchor_patch_dim
        learned = self.anchor_patch_norm(out[..., :Cd].reshape(A, J * Cd))
        rgb = out[..., Cd:].reshape(A, J * 3)
        emb = self.anchor_patch_embed(torch.cat([learned, rgb], -1))
        emb = emb * valid[:, None].to(emb.dtype)
        layout = self._window_child_layout(
            sx, sy, out[..., Cd:], view, c2w, valid, cent, normal, radius, H, W, Ks
        )
        return (emb, layout)

    @torch.no_grad()
    def _window_child_layout(self, sx, sy, win_rgb, view, c2w, valid, cent, normal, radius, H, W, Ks):
        """Fixed child <-> window-block correspondence (child_layout=source_window).

        ``sx, sy [A,J]`` window sample pixels (half-pixel-centre convention,
        unwrapped), ``win_rgb [A,J,3]``. Child c owns the c-th (k/g)^2 block
        (row-major). Returns dict with ``base [A,C,3]`` (block-centre ray cut
        with the anchor tangent plane; fallback: the anchor's along-ray
        distance), unit world directions ``e_u, e_v, e_r [A,C,3]`` (image
        right, image down, ray), ``cell [A,1]`` (metric child-block size) and
        ``seed [A,C,3]`` (block mean RGB). Pad anchors get base = centre and
        the anchor colour is overwritten by the decoder's pad mask anyway.
        """
        A = sx.shape[0]
        k = self.anchor_patch_window
        g = int(round(math.sqrt(self.n_children)))
        b = k // g

        def blocks(x):
            x = x.reshape(A, g, b, g, b, *x.shape[2:])
            return x.mean(dim=(2, 4)).reshape(A, g * g, *x.shape[5:])

        bx, by = (blocks(sx), blocks(sy))
        seed = blocks(win_rgb).clamp(0.0, 1.0)

        def ray_cam(u, v):
            if Ks is None:
                lon = (u / W - 0.5) * 2.0 * math.pi
                lat = (v / H - 0.5) * math.pi
                d = torch.stack(
                    [torch.cos(lat) * torch.sin(lon), torch.sin(lat), torch.cos(lat) * torch.cos(lon)], -1
                )
            else:
                Kinv = torch.linalg.inv(Ks[view].float())[:, None]
                pix = torch.stack([u - 0.5, v - 0.5, torch.ones_like(u)], -1)
                d = torch.einsum("acij,acj->aci", Kinv.expand(-1, u.shape[1], -1, -1), pix)
            return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-08)

        R = c2w[:, None, :3, :3]

        def to_world(d):
            return torch.einsum("acij,acj->aci", R.expand(-1, d.shape[1], -1, -1), d)

        d_c = to_world(ray_cam(bx, by))
        e_u = to_world(ray_cam(bx + 0.5, by)) - to_world(ray_cam(bx - 0.5, by))
        e_v = to_world(ray_cam(bx, by + 0.5)) - to_world(ray_cam(bx, by - 0.5))
        e_u = e_u / e_u.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        e_v = e_v / e_v.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        t = c2w[:, None, :3, 3]
        rel = cent.float()[:, None] - t
        s_fall = (rel * d_c).sum(-1)
        n = normal.float()[:, None]
        ndotd = (n * d_c).sum(-1)
        s_plane = (n * rel).sum(-1) / torch.where(ndotd.abs() > 1e-06, ndotd, torch.ones_like(ndotd))
        rng = rel.norm(dim=-1)
        ok = (ndotd.abs() > 0.2) & (s_plane > 0.5 * rng) & (s_plane < 2.0 * rng)
        s_ray = torch.where(ok, s_plane, s_fall).clamp_min(0.0001)
        base = t + s_ray[..., None] * d_c
        base = torch.where(valid[:, None, None], base, cent.float()[:, None])
        cell = 2.0 * self.anchor_patch_extent * radius.float() / g
        return dict(
            base=base, e_u=e_u, e_v=e_v, e_r=d_c, cell=cell, seed=seed, source_view=view, source_valid=valid
        )

    def _project_pano(self, cent, poses):
        """Project world points ``cent`` ``[A,3]`` into each pano camera.

        Returns grid_sample coords ``grid`` ``[S,A,1,2]`` in [-1,1] and the
        anchor's along-ray distance ``dist`` ``[S,A]`` from each camera.
        Camera frame = OpenCV (+X right, +Y down, +Z fwd); equirect layout
        matches ``equirect_ray_grid_torch``.
        """
        poses.shape[0]
        R = poses[:, :3, :3].float()
        t = poses[:, :3, 3].float()
        rel = cent[None] - t[:, None]
        p_cam = torch.einsum("sji,saj->sai", R, rel)
        dist = p_cam.norm(dim=-1).clamp_min(1e-06)
        d = p_cam / dist[..., None]
        yaw = torch.asin(d[..., 1].clamp(-1.0, 1.0))
        pitch = torch.atan2(d[..., 0], d[..., 2])
        gy = (yaw / math.pi + 0.5) * 2.0 - 1.0
        gx = (pitch / (2.0 * math.pi) + 0.5) * 2.0 - 1.0
        grid = torch.stack([gx, gy], dim=-1)[:, :, None, :]
        return (grid, dist)

    @staticmethod
    def _project_pinhole(cent, poses, Ks, H: int, W: int):
        """Project world points ``cent`` ``[A,3]`` into pinhole cameras.

        poses ``[S,4,4]`` c2w (OpenCV), Ks ``[S,3,3]``. Returns grid_sample
        coords ``[S,A,1,2]`` in [-1,1] (align_corners=False, half-pixel
        centres), the per-camera along-ray (Euclidean) distance ``[S,A]``
        (matching ``_project_pano`` — dataset depth maps are along-ray for
        BOTH modes) and an in-frustum mask ``[S,A]`` (in front of the camera
        and inside the image).
        """
        R = poses[:, :3, :3].float()
        t = poses[:, :3, 3].float()
        rel = cent[None] - t[:, None]
        p_cam = torch.einsum("sji,saj->sai", R, rel)
        z = p_cam[..., 2]
        z_safe = z.clamp_min(1e-06)
        u = Ks[:, 0, 0, None] * p_cam[..., 0] / z_safe + Ks[:, 0, 2, None]
        v = Ks[:, 1, 1, None] * p_cam[..., 1] / z_safe + Ks[:, 1, 2, None]
        gx = (u + 0.5) / W * 2.0 - 1.0
        gy = (v + 0.5) / H * 2.0 - 1.0
        infrust = (z > 0.0001) & (gx.abs() <= 1.0) & (gy.abs() <= 1.0)
        grid = torch.stack([gx, gy], dim=-1)[:, :, None, :]
        dist = p_cam.norm(dim=-1).clamp_min(1e-06)
        return (grid, dist, infrust)

    @staticmethod
    def _pinhole_ray_grid(Ks: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Unit camera-frame ray directions ``[S,H,W,3]`` from ``Ks [S,3,3]``."""
        device = Ks.device
        uu = torch.arange(W, device=device, dtype=torch.float32)
        vv = torch.arange(H, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(vv, uu, indexing="ij")
        pix = torch.stack([gx, gy, torch.ones_like(gx)], dim=-1)
        dirs = torch.einsum("sij,hwj->shwi", torch.linalg.inv(Ks.float()), pix)
        return dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-08)

    def _project(self, pts, poses, Ks, H, W):
        """Dispatch pano / pinhole projection -> ``grid [S,N,1,2]``, ``dist
        [S,N]``, ``infrust [S,N] or None``."""
        if isinstance(Ks, ViewCameras):
            erp = Ks.equirect
            grids, distances, frusta = ([], [], [])
            for i in range(poses.shape[0]):
                grid, dist, frustum = self._project(
                    pts, poses[i : i + 1], None if bool(erp[i]) else Ks.intrinsics[i : i + 1], H, W
                )
                grids.append(grid)
                distances.append(dist)
                frusta.append(torch.ones_like(dist, dtype=torch.bool) if frustum is None else frustum)
            return (torch.cat(grids), torch.cat(distances), torch.cat(frusta))
        if Ks is None:
            grid, dist = self._project_pano(pts, poses)
            return (grid, dist, None)
        return self._project_pinhole(pts, poses, Ks, H, W)

    @staticmethod
    def _wrap_grid_x(grid: torch.Tensor, pano: bool) -> torch.Tensor:
        """Normalised grid coords ``[...,2]``: wrap x for pano (ERP seam),
        clamp y; pinhole leaves both to border padding."""
        if torch.is_tensor(pano) and pano.numel() > 1:
            wrapped = GaussianHead._wrap_grid_x(grid, True)
            mask = pano.reshape(-1, *[1] * (grid.ndim - 1))
            return torch.where(mask, wrapped, grid)
        if not pano:
            return grid
        gx = (grid[..., 0] + 1.0) % 2.0 - 1.0
        return torch.stack([gx, grid[..., 1].clamp(-1.0, 1.0)], dim=-1)

    def _projective_features(self, cent, normal, feat_maps, poses, depth, valid, Ks, kmap):
        """Fuse depth-tested DPT and color features at each anchor."""
        S = feat_maps[0].shape[0]
        A = cent.shape[0]
        H, W = (depth.shape[1], depth.shape[2])
        pano = Ks.equirect if isinstance(Ks, ViewCameras) else Ks is None
        grid, dist, infrust = self._project(cent, poses, Ks, H, W)
        dgrid = depth[:, None].float()
        vgrid = valid[:, None].float()

        def sample_scalar(g, src_map):
            return F.grid_sample(src_map, g, mode="nearest", align_corners=False, padding_mode="border")[
                :, 0, :, 0
            ]

        gt_d = sample_scalar(grid, dgrid)
        gt_v = sample_scalar(grid, vgrid) > 0.5
        visible = gt_v & (gt_d > 0) & ((gt_d - dist).abs() < self.proj_occ_tol * dist)
        if infrust is not None:
            visible = visible & infrust
        w = visible.float()
        R = poses[:, :3, 3].float()
        view_dir = R[:, None] - cent[None]
        view_dir = view_dir / view_dir.norm(dim=-1, keepdim=True).clamp_min(1e-08)

        def sample_feats(g):
            samps = []
            for fm in feat_maps:
                sp = F.grid_sample(fm, g, mode="bilinear", align_corners=False, padding_mode="border")
                samps.append(sp[..., 0].permute(0, 2, 1))
            return torch.cat(samps, dim=-1)

        fus = self.proj_view_fusion
        # The two relative offset channels of the trained MLP are zero at the projected center.
        J = 1
        grid_win = self._wrap_grid_x(grid, pano)
        k_win = (
            F.grid_sample(kmap, grid_win, mode="bilinear", align_corners=False, padding_mode="border")[..., 0]
            .permute(0, 2, 1)
            .reshape(S, A, J, -1)
        )
        d_win = sample_scalar(grid_win, dgrid).reshape(S, A, J)
        v_win = (sample_scalar(grid_win, vgrid) > 0.5).reshape(S, A, J)
        dist_ = dist[..., None]
        dd_win = ((d_win - dist_) / dist_.clamp_min(1e-06)).clamp(-1.0, 1.0)
        vis_win = v_win & (d_win > 0) & ((d_win - dist_).abs() < self.proj_occ_tol * dist_)
        if infrust is not None:
            vis_win = vis_win & infrust[..., None]
        dir_local = ProjectiveViewFusion.local_view_dir(view_dir, normal.float())
        mean_dist = dist.mean(dim=0, keepdim=True).clamp_min(1e-06)
        logd = torch.log(dist.clamp_min(1e-06) / mean_dist)
        rel_win = torch.cat(
            [
                dd_win[..., None],
                dir_local[:, :, None, :].expand(S, A, J, 3),
                vis_win.float()[..., None],
                v_win.float()[..., None],
                logd[:, :, None, None].expand(S, A, J, 1),
                grid.new_zeros(S, A, 1, 2),
            ],
            dim=-1,
        )
        attn = fus.weights(k_win, w, rel_win)
        return fus.combine(sample_feats(grid), attn, w, dir_local)

    def _window_child_means(self, dxyz, radius, layout):
        """The same final positions are used for observation lookup and rendering."""
        off = torch.tanh(dxyz)
        cell = layout["cell"][:, None]
        return (
            layout["base"]
            + off[..., 0:1] * self.child_window_offset_mult * cell * layout["e_u"]
            + off[..., 1:2] * self.child_window_offset_mult * cell * layout["e_v"]
            + off[..., 2:3] * self.child_window_depth_mult * radius[:, None] * layout["e_r"]
        )

    def _decode_splats(self, cent, radius, pad_mask, dec_feat, window_layout):
        """Decode the children in the local ray frame of the source window."""
        A, Cc = len(cent), self.n_children
        dxyz, dlog_scale, dquat_raw, opa, drgb, rest_sh = self.decoder(dec_feat)
        identity = torch.zeros_like(dquat_raw)
        identity[..., 0] = 1.0
        quats = F.normalize(dquat_raw + identity, dim=-1, eps=1e-8)
        r_base = (radius * (1.0 / math.sqrt(Cc)) * self.free_scale_init_mult)[:, None]
        scales = r_base * torch.exp(dlog_scale.clamp(-self.scale_logspan, self.scale_logspan))
        scales = torch.minimum(scales, (radius * self.scale_max_mult)[:, None]).clamp_max(
            self.scale_safety_max
        )
        means = self._window_child_means(dxyz, radius, window_layout)
        seed = window_layout["seed"].to(cent.dtype)
        color = (seed + self.rgb_residual_scale * torch.tanh(drgb)).clamp(0.0, 1.0)
        sh = torch.zeros(A, Cc, self.nums_sh, 3, device=cent.device, dtype=cent.dtype)
        sh[..., 0, :] = (color - 0.5) / 0.28209479177387814
        sh[..., 1:, :] = rest_sh.reshape(A, Cc, self.nums_sh - 1, 3)
        opacities = torch.sigmoid(opa.squeeze(-1) + _logit(self.init_opacity)) * pad_mask[:, None].to(
            opa.dtype
        )
        opa_logit = torch.logit(opacities.float().clamp(0.0001, 0.9999))
        attrs = GaussianConfidenceHead.child_attributes(
            cent.float(),
            radius.float(),
            means.float(),
            scales.float(),
            opa_logit[..., None],
            sh[..., 0, :].float(),
        )
        sigma = self.confidence_head(dec_feat, attrs)
        aniso = (
            F.relu(
                torch.log(scales.amax(-1) / scales.amin(-1).clamp_min(1e-8)) - math.log(self.aniso_ratio_max)
            )
            ** 2
        )
        reg = aniso[pad_mask].mean() if pad_mask.any() else aniso.sum() * 0.0
        splats = dict(means=means, quats=quats, scales=scales, opacities=opacities, sh=sh, sigma=sigma)
        return {k: v.flatten(0, 1) for k, v in splats.items()}, reg

    def _render_supervision_state(
        self,
        splats: Dict[str, torch.Tensor],
        views: Dict[str, torch.Tensor],
        context_views: int,
        equirect: bool,
    ) -> Dict[str, torch.Tensor]:
        """Render one recurrent Gaussian state in the normal loss layout."""
        models = camera_models(views)
        if (models == 2).any() and (models == 1).any():
            from .mixed_projection import render_mixed_supervision

            return render_mixed_supervision(self, splats, views, context_views)
        images = views["img"]
        poses_all = views["camera_poses"]
        vmask_all = views["valid_mask"]
        B, _, _, H, W = images.shape
        S = int(context_views)
        Ks_all = None if equirect else views["camera_intrs"]
        disocc_faces = None
        sf = {k: v.float() for k, v in splats.items()}
        if equirect:
            sup_mask = vmask_all.bool().clone()
            row_ok = sup_mask[:, :S].any(dim=-1, keepdim=True)
            sup_mask[:, :S] = row_ok.expand_as(sup_mask[:, :S])
            disocc_pano = None
            if self.pano_covis_mask and images.shape[1] > S:
                with torch.no_grad():
                    covis = self.gs_renderer._pano_covisibility_mask(views, S)
                synth = views["is_synthetic"].reshape(B)
                synth_v = synth.view(B, 1, 1, 1)
                disocc_pano = sup_mask[:, S:] & ~covis & synth_v
                sup_mask[:, S:] &= covis | ~synth_v
            rendered_colors, rendered_depths, rendered_alphas, gt_colors, gt_depths, valid_sup = (
                self.gs_renderer._render_pano(
                    sf,
                    poses_all.float(),
                    images.permute(0, 1, 3, 4, 2).float(),
                    views["depthmap"].float(),
                    sup_mask,
                )
            )
            S_ctx = S * 6
            if disocc_pano is not None and disocc_pano.any():
                fsz = self.gs_renderer.pano_face_size
                ffov = self.gs_renderer.pano_face_fov_deg
                d_faces = equirect_to_faces(disocc_pano.unsqueeze(2).float(), fsz, ffov, mode="nearest")
                V_tgt = images.shape[1] - S
                d_faces = d_faces.squeeze(-3).reshape(B, V_tgt * 6, fsz, fsz) > 0.5
                disocc_faces = torch.cat(
                    [torch.zeros(B, S_ctx, fsz, fsz, dtype=torch.bool, device=d_faces.device), d_faces],
                    dim=1,
                )
        else:
            rc_list, rd_list, ra_list = ([], [], [])
            first = 0
            for i in range(first, images.shape[1], 4):
                end = min(i + 4, images.shape[1])
                rc, rd, ra = self.gs_renderer.rasterizer.rasterize_batches(
                    sf["means"],
                    sf["quats"],
                    sf["scales"],
                    sf["opacities"],
                    sf["sh"],
                    poses_all[:, i:end].detach().float(),
                    Ks_all[:, i:end, :3, :3].detach().float(),
                    width=W,
                    height=H,
                    sh_degree=self.gs_renderer.sh_degree,
                )
                rc_list.append(rc)
                rd_list.append(rd)
                ra_list.append(ra)
            rendered_colors = torch.cat(rc_list, dim=1)
            rendered_depths = torch.cat(rd_list, dim=1)
            rendered_alphas = torch.cat(ra_list, dim=1)
            gt_colors = images[:, first:].permute(0, 1, 3, 4, 2).float()
            V_r = images.shape[1] - first
            ray_z = self._pinhole_ray_grid(Ks_all[:, first:, :3, :3].reshape(B * V_r, 3, 3).float(), H, W)[
                ..., 2
            ].reshape(B, V_r, H, W)
            gt_depths = views["depthmap"][:, first:].float() * ray_z
            valid_sup = vmask_all.bool().clone()
            valid_sup[:, :S] = True
            S_ctx = S
            if images.shape[1] > S:
                with torch.no_grad():
                    gt_range = views["depthmap"]
                    known_context = (gt_range[:, :S] > 0).flatten(1).any(1)
                    known_target = (gt_range[:, S:] > 0).flatten(2).any(2)
                    known = known_context[:, None] & known_target
                    if known.any():
                        target_covis = calculate_unprojected_mask(views, S)
                        valid_sup[:, S:] &= target_covis | ~known[..., None, None]
        valid_sup = valid_sup.clone()
        cover = rendered_alphas[:, S_ctx:, ..., 0] > 0.1
        valid_sup[:, S_ctx:] &= cover
        result = {
            "rendered_colors": rendered_colors,
            "rendered_depths": rendered_depths,
            "rendered_alphas": rendered_alphas,
            "gt_colors": gt_colors,
            "gt_depths": gt_depths,
            "valid_masks": valid_sup.bool(),
            "render_context_views": S_ctx,
        }
        if disocc_faces is not None:
            disocc_faces[:, S_ctx:] &= cover
            result["disocc_masks"] = disocc_faces
        if "sigma" in splats:
            result.update(self._render_confidence_state(sf, views, S, S_ctx, equirect, Ks_all, H, W, result))
        return result

    def _render_confidence_state(self, sf, views, S, S_ctx, equirect, Ks_all, H, W, render_state):
        """Target-only sigma render + the residual it is calibrated on.

        Geometry/opacity are DETACHED here, so the confidence NLL can only
        reach ``sigma`` — never move or hide a Gaussian. RGB rendering above is
        untouched (bit-identical to a run without the head). Inference uses
        the fused ``extra_channels`` path instead; both composite sigma the
        same way (transmittance-weighted sum), so calibration transfers.
        """
        poses_t = views["camera_poses"][:, S:].detach().float()
        if poses_t.shape[1] == 0:
            return {}
        geom = {k: sf[k].detach() for k in ("means", "quats", "scales", "opacities")}
        sig3 = sf["sigma"].reshape(sf["sigma"].shape[0], -1, 1).expand(-1, -1, 3)
        if equirect:
            Fs = self.gs_renderer.pano_face_size
            sig_list = []
            for i in range(poses_t.shape[1]):
                sc, _, _ = self.gs_renderer.rasterizer.rasterize_cubemap_batches(
                    geom["means"],
                    geom["quats"],
                    geom["scales"],
                    geom["opacities"],
                    sig3,
                    poses_t[:, i : i + 1],
                    face_size=Fs,
                    fov_deg=self.gs_renderer.pano_face_fov_deg,
                    sh_degree=None,
                )
                sig_list.append(sc.reshape(sc.shape[0], 6, Fs, Fs, 3)[..., :1])
            sigma_acc = torch.cat(sig_list, dim=1)
        else:
            sig_list = []
            for i in range(0, poses_t.shape[1], 4):
                sc, _, _ = self.gs_renderer.rasterizer.rasterize_batches(
                    geom["means"],
                    geom["quats"],
                    geom["scales"],
                    geom["opacities"],
                    sig3,
                    poses_t[:, i : i + 4],
                    Ks_all[:, S + i : S + i + 4, :3, :3].detach().float(),
                    width=W,
                    height=H,
                    sh_degree=None,
                )
                sig_list.append(sc[..., :1])
            sigma_acc = torch.cat(sig_list, dim=1)
        with torch.no_grad():
            pred = render_state["rendered_colors"][:, S_ctx:].float()
            gt = render_state["gt_colors"][:, S_ctx:].float()
            alpha = render_state["rendered_alphas"][:, S_ctx:, ..., 0].float()
            residual = render_residual(pred, gt, self.confidence_residual_grad_weight)
            mask = render_state["valid_masks"][:, S_ctx:].clone()
            disocc = render_state.get("disocc_masks")
            if disocc is not None:
                mask |= disocc[:, S_ctx:]
            mask &= alpha > self.confidence_alpha_thresh
            if self.training and mask.any():
                self.confidence_head.update_sigma_ref(residual[mask].median())
        return {"rendered_sigmas": sigma_acc, "conf_residual": residual, "conf_masks": mask}

    def forward(self, views, geometry, *, render=False):
        """Input views precede supervision views. No target pixels enter the decoder."""
        images = views["img"]
        pts, depth, valid, conf, features = geometry
        B, S, H, W = depth.shape
        models = camera_models(views)
        if "is_target" in views:
            expected = torch.arange(images.shape[1], device=images.device) >= S
            if not torch.equal(views["is_target"].bool(), expected[None].expand(B, -1)):
                raise ValueError("Expected the context views followed by targets")
        splats, regularizers = [], []
        for i in range(B):
            eq = models[i, :S] == 2
            mode = bool(eq.all()) if eq.all() or (~eq).all() else eq
            intr = None if eq.all() else views["camera_intrs"][i, :S, :3, :3].float()
            if not eq.all() and eq.any():
                intr = ViewCameras(intr, eq)
            poses = views["camera_poses"][i, :S]
            rgb = images[i, :S]
            mask = self._filter_anchor_candidate_mask(pts[i], valid[i].bool(), poses[:, :3, 3].float())
            cent, normal, radius, active, origin, scale, knn, pixels = self._build_anchors(
                pts[i], rgb.permute(0, 2, 3, 1), mask, poses[:, :3, 3], conf[i], mode, intr
            )
            taps = features[i].float()
            dense = self.dense_query_head(taps, rgb.float(), equirect=mode)
            xyz, token_valid = self._token_xyz_norm(pts[i], mask, origin, scale)
            kv = self.dvlt_kv_in(taps[:, -768:].permute(0, 2, 3, 1).reshape(-1, 768))
            maps = [dense.float(), rgb.float()]
            kmap = self.proj_view_fusion.k_map(maps[0])
            # All views participate in every chunk of queries.
            size = len(cent) if torch.is_grad_enabled() else self.chunk_size
            projected = torch.cat(
                [
                    self._projective_features(
                        cent[j : j + size],
                        normal[j : j + size],
                        maps,
                        poses,
                        depth[i].float(),
                        mask,
                        intr,
                        kmap,
                    )
                    for j in range(0, len(cent), size)
                ]
            )
            q = self.dense_query_in(projected[:, :128])
            keep = token_valid.flatten()
            context = self.aggregator(
                q.to(kv.dtype),
                (cent - origin[None]) / scale,
                kv[keep],
                xyz.reshape(-1, 3)[keep],
                local_xyz=cent,
                local_normal=normal,
                local_radius=radius,
                knn_idx=knn,
                valid=active,
            )
            patch, layout = self._anchor_patch_features(
                dense, rgb, pixels, cent, radius, poses, intr, normal=normal
            )
            dec_feat = torch.cat([context.float(), projected[:, 128:], patch], -1)
            splat, reg = self._decode_splats(cent, radius, active, dec_feat, layout)
            splats.append(splat)
            regularizers.append(reg)
        result = {k: torch.stack([s[k] for s in splats]) for k in splats[0]}
        result["sigma"] = result["sigma"][..., None]
        if not render:
            return result
        with torch.autocast(device_type=images.device.type, enabled=False):
            pred = self._render_supervision_state(result, views, S, bool((models == 2).all()))
        pred["query_scale_reg"] = torch.stack(regularizers).mean()
        return pred
