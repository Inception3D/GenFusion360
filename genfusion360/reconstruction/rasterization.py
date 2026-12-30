# Modified for GenFusion360. See licenses/.
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch import Tensor

from genfusion360.reconstruction.cubemap import (
    CUBE_FACE_NAMES,
    cube_face_local_rotations,
    face_intrinsics,
)
from genfusion360.reconstruction.equirect import equirect_ray_grid_torch, equirect_to_faces


def _face_ray_z(face_size: int, fov_deg: float, device, dtype):
    """Return [F, F] ``ray_face.z`` (cosine of angle to face +Z axis), used to
    convert along-ray distance into z-depth in the face camera frame.
    """
    fx = fy = face_size / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    cx = cy = face_size / 2.0
    u = torch.arange(face_size, device=device, dtype=dtype) + 0.5
    v = torch.arange(face_size, device=device, dtype=dtype) + 0.5
    uu, vv = torch.meshgrid(u, v, indexing="xy")
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    return 1.0 / torch.sqrt(dx * dx + dy * dy + 1.0)


def _pano_to_face_cams(pano_c2w, face_size: int, fov_deg: float = 90.0):
    """For each pano camera, generate 6 cube-face pinhole cameras sharing
    the same optical center.

    Args:
        pano_c2w  : ``[..., 4, 4]`` pano camera-to-world matrices.
        face_size : output face image size (square).
        fov_deg   : face FOV (default 90).

    Returns:
        face_c2w : ``[..., 6, 4, 4]``
        face_K   : ``[3, 3]`` shared across all faces.
    """
    device = pano_c2w.device
    dtype = pano_c2w.dtype
    R_locals = cube_face_local_rotations()
    R_faces = torch.stack(
        [torch.from_numpy(R_locals[n]).to(device=device, dtype=dtype) for n in CUBE_FACE_NAMES]
    )  # [6, 3, 3]

    pano_R = pano_c2w[..., :3, :3]
    pano_t = pano_c2w[..., :3, 3]
    face_R = torch.einsum("...ij,fjk->...fik", pano_R, R_faces)  # [..., 6, 3, 3]
    face_t = pano_t.unsqueeze(-2).expand(*pano_t.shape[:-1], 6, 3).contiguous()  # [..., 6, 3]
    face_c2w = pano_c2w.new_zeros((*pano_c2w.shape[:-2], 6, 4, 4))
    face_c2w[..., :3, :3] = face_R
    face_c2w[..., :3, 3] = face_t
    face_c2w[..., 3, 3] = 1.0

    K_np = face_intrinsics(face_size, fov_deg)  # [3, 3] float32
    face_K = torch.from_numpy(K_np).to(device=device, dtype=dtype)
    return face_c2w, face_K


class Rasterizer:
    eps2d = 0.05
    packed = True
    sparse_grad = False
    rasterization_mode = "classic"
    distributed = False
    camera_model = "pinhole"

    def rasterize_splats(
        self,
        means,
        quats,
        scales,
        opacities,
        colors,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        extra_channels: Optional[Tensor] = None,
        **kwargs,
    ) -> Tuple[Tensor, ...]:
        """Returns ``(colors, depths, alphas)``; with ``extra_channels``
        (``[N, E]`` view-independent per-Gaussian values, e.g. confidence)
        returns ``(colors, depths, alphas, extras)`` where ``extras`` is
        ``[C, H, W, E]`` alpha-composited in the SAME pass as RGB (transmittance
        weighted sum, NOT divided by alpha). SH is evaluated here in that case
        so the extra channels can ride along as plain colours."""
        viewmats = torch.linalg.inv(camtoworlds)  # [C, 4, 4]
        absgrad = False
        n_extra = 0
        if extra_channels is not None:
            n_extra = int(extra_channels.shape[-1])
            colors, kwargs = self._fuse_extra_channels(means, colors, camtoworlds, extra_channels, kwargs)
        from gsplat.rendering import rasterization

        render_colors, render_alphas, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=self.packed,
            absgrad=absgrad,
            sparse_grad=self.sparse_grad,
            rasterize_mode=self.rasterization_mode,
            distributed=self.distributed,
            camera_model=self.camera_model,
            render_mode="RGB+ED",
            eps2d=self.eps2d,
            **kwargs,
        )
        return self._split_render_channels(render_colors, render_alphas, n_extra)

    @staticmethod
    def _split_render_channels(render_colors, render_alphas, n_extra: int):
        """[..., 3 + E + 1] -> rgb, depth, alpha (+ extras when E > 0)."""
        rgb = render_colors[..., :3]
        depth = render_colors[..., 3 + n_extra :]
        if n_extra == 0:
            return rgb, depth, render_alphas
        return rgb, depth, render_alphas, render_colors[..., 3 : 3 + n_extra]

    @staticmethod
    def _fuse_extra_channels(means, colors, camtoworlds, extra_channels, kwargs):
        """Pre-evaluate SH (if any) into per-camera RGB and append the
        view-independent extra channels: ``[C, N, 3 + E]``, ``sh_degree`` is
        dropped from kwargs so gsplat treats the result as plain colours.
        Mirrors gsplat's own SH path (``clamp_min(sh + 0.5, 0)``)."""
        kwargs = dict(kwargs)
        sh_degree = kwargs.pop("sh_degree", None)
        C = camtoworlds.shape[0]
        N = means.shape[0]
        extra = extra_channels.to(means.dtype).reshape(N, -1)
        if sh_degree is not None:
            campos = camtoworlds[:, :3, 3]  # [C, 3]
            dirs = means[None] - campos[:, None]  # [C, N, 3]
            shs = colors[None].expand(C, -1, -1, -1)  # [C, N, K, 3]
            from gsplat.cuda._wrapper import spherical_harmonics

            rgb = spherical_harmonics(sh_degree, dirs, shs)  # [C, N, 3]
            rgb = torch.clamp_min(rgb + 0.5, 0.0)
        elif colors.dim() == 2:
            rgb = colors[None].expand(C, -1, -1)  # [C, N, 3]
        else:
            rgb = colors  # [C, N, 3]
        fused = torch.cat([rgb, extra[None].expand(C, -1, -1)], dim=-1)
        return fused, kwargs

    def rasterize_batches(
        self,
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        extra_channels=None,
        **kwargs,
    ):
        """Pinhole batch render. ``extra_channels`` (``[B, N, E]``) adds a 4th
        return value ``extras [B, V, H, W, E]``; see ``rasterize_splats``."""
        rendered_colors, rendered_depths, rendered_alphas = [], [], []
        rendered_extras = []
        batch_size = len(means)
        # Ensure CUDA current device matches input tensors to avoid ordinal errors
        if torch.cuda.is_available() and viewmats.is_cuda:
            torch.cuda.set_device(viewmats.get_device())

        for i in range(batch_size):
            means_i = means[i]  # [N, 4]
            quats_i = quats[i]  # [N, 4]
            scales_i = scales[i]  # [N, 3]
            opacities_i = opacities[i]  # [N,]
            colors_i = colors[i]  # [N, 3]
            viewmats_i = viewmats[i]  # [V, 4, 4]
            Ks_i = Ks[i]  # [V, 3, 3]

            out = self.rasterize_splats(
                means_i,
                quats_i,
                scales_i,
                opacities_i,
                colors_i,
                viewmats_i,
                Ks_i,
                width,
                height,
                extra_channels=None if extra_channels is None else extra_channels[i],
                **kwargs,
            )
            render_colors_i, render_depths_i, render_alphas_i = out[:3]

            rendered_colors.append(render_colors_i)  # V H W 3
            rendered_depths.append(render_depths_i)  # V H W 1
            rendered_alphas.append(render_alphas_i)  # V H W 1
            if extra_channels is not None:
                rendered_extras.append(out[3])  # V H W E

        rendered_colors = torch.stack(rendered_colors, dim=0)  # B V H W 3
        rendered_depths = torch.stack(rendered_depths, dim=0)  # B V H W 1
        rendered_alphas = torch.stack(rendered_alphas, dim=0)  # B V H W 1

        if extra_channels is not None:
            return (rendered_colors, rendered_depths, rendered_alphas, torch.stack(rendered_extras, dim=0))
        return rendered_colors, rendered_depths, rendered_alphas

    def rasterize_cubemap_batches(
        self,
        means,
        quats,
        scales,
        opacities,
        colors,
        pano_viewmats,
        face_size: int,
        fov_deg: float = 90.0,
        extra_channels=None,
        **kwargs,
    ):
        """Pano variant: for each pano view, render 6 cube-face pinhole images.

        Args:
            pano_viewmats : ``[B, V, 4, 4]`` pano camera-to-world matrices.
            face_size : square face image side in pixels.
            fov_deg : face FOV (default 90; inference uses 100 with feather blend).
            extra_channels : optional ``[B, N, E]`` view-independent per-Gaussian
                values (e.g. ``splats["sigma"]`` / ``splats["confidence"]``),
                alpha-composited in the same pass as RGB.

        Returns:
            colors  : ``[B, V, 6, F, F, 3]``
            depths  : ``[B, V, 6, F, F, 1]`` (z-depth in each face cam frame)
            alphas  : ``[B, V, 6, F, F, 1]``
            extras  : ``[B, V, 6, F, F, E]`` — only when ``extra_channels`` is
                given. Transmittance-weighted SUM (not divided by alpha): holes
                (alpha ~ 0) come out ~0 without special casing.
        """
        B, V = pano_viewmats.shape[:2]
        face_c2w, face_K = _pano_to_face_cams(pano_viewmats, face_size, fov_deg)  # [B,V,6,4,4], [3,3]

        if torch.cuda.is_available() and pano_viewmats.is_cuda:
            torch.cuda.set_device(pano_viewmats.get_device())

        rendered_colors, rendered_depths, rendered_alphas = [], [], []
        rendered_extras = []
        for i in range(B):
            vm_i = face_c2w[i].reshape(V * 6, 4, 4)
            Ks_i = face_K[None].expand(V * 6, -1, -1)
            out = self.rasterize_splats(
                means[i],
                quats[i],
                scales[i],
                opacities[i],
                colors[i],
                vm_i,
                Ks_i,
                face_size,
                face_size,
                extra_channels=None if extra_channels is None else extra_channels[i],
                **kwargs,
            )
            rc, rd, ra = out[:3]
            rendered_colors.append(rc.reshape(V, 6, face_size, face_size, 3))
            rendered_depths.append(rd.reshape(V, 6, face_size, face_size, 1))
            rendered_alphas.append(ra.reshape(V, 6, face_size, face_size, 1))
            if extra_channels is not None:
                rendered_extras.append(out[3].reshape(V, 6, face_size, face_size, -1))

        result = (
            torch.stack(rendered_colors, dim=0),
            torch.stack(rendered_depths, dim=0),
            torch.stack(rendered_alphas, dim=0),
        )
        if extra_channels is not None:
            result = result + (torch.stack(rendered_extras, dim=0),)
        return result


class GaussianSplatRenderer(nn.Module):
    def __init__(self, face_size=256):
        super().__init__()
        self.sh_degree = 1
        self.pano_face_size = face_size
        self.pano_face_fov_deg = 90.0
        self.rasterizer = Rasterizer()

    @torch.no_grad()
    def _pano_covisibility_mask(self, views, context_nums, rel_tol=0.05, abs_tol=0.05):
        """Per target-pano-pixel co-visibility mask (spherical analog of
        ``calculate_unprojected_mask``, which is pinhole-only).

        A target pixel is co-visible if its GT surface point (target along-ray
        dist unprojected to world) reprojects DEPTH-CONSISTENTLY into at least
        one context view: project the world point into each context camera via
        the equirect convention, sample that context's GT along-ray dist at the
        reprojected direction, and require |r - d_ctx| <= abs_tol + rel_tol*r
        (r = distance from the context camera to the point). Model-independent,
        so masking the render loss with it does NOT create the "go transparent
        to dodge loss" incentive of the rendered-alpha mask.

        Returns a bool ``[B, V, H, W]`` (target views only).
        """
        dist = views["depthmap"]
        if dist.dim() == 5:
            dist = dist.squeeze(-1)
        poses = views["camera_poses"]
        B, N, H, W = dist.shape
        S = context_nums
        V = N - S
        device = dist.device
        dtype = torch.float32
        ray_grid = equirect_ray_grid_torch(H, W, device=device, dtype=dtype)  # [H, W, 3]

        tdist = dist[:, S:].to(dtype)  # [B, V, H, W]
        tpose = poses[:, S:].to(dtype)
        Rt = tpose[..., :3, :3]  # [B, V, 3, 3]
        tt = tpose[..., :3, 3]  # [B, V, 3]
        pts_cam = tdist[..., None] * ray_grid[None, None]  # [B, V, H, W, 3]
        pts_world = torch.einsum("bvij,bvhwj->bvhwi", Rt, pts_cam) + tt[:, :, None, None, :]

        vm = views.get("valid_mask")
        if vm is not None:
            tgt_valid = vm[:, S:].bool().to(device)
            ctx_valid = vm[:, :S].float().to(device)
        else:
            tgt_valid = torch.ones(B, V, H, W, dtype=torch.bool, device=device)
            ctx_valid = torch.ones(B, S, H, W, device=device)
        tgt_valid = tgt_valid & torch.isfinite(tdist) & (tdist > 0)

        cdist = dist[:, :S].to(dtype)  # [B, S, H, W]
        cpose = poses[:, :S].to(dtype)
        covis = torch.zeros(B, V, H, W, dtype=torch.bool, device=device)
        for s in range(S):
            Rc = cpose[:, s, :3, :3]  # [B, 3, 3]
            tc = cpose[:, s, :3, 3]  # [B, 3]
            rel = pts_world - tc[:, None, None, None, :]  # [B, V, H, W, 3]
            x_cam = torch.einsum("bji,bvhwj->bvhwi", Rc, rel)  # world->cam: R^T rel
            r = x_cam.norm(dim=-1).clamp_min(1e-8)  # [B, V, H, W]
            ray = x_cam / r[..., None]
            gx = torch.atan2(ray[..., 0], ray[..., 2]) / math.pi
            gy = 2.0 * torch.asin(ray[..., 1].clamp(-1 + 1e-6, 1 - 1e-6)) / math.pi
            grid = torch.stack([gx, gy], dim=-1).reshape(B, V * H, W, 2)
            cd = cdist[:, s][:, None]  # [B, 1, H, W]
            cd_s = Fn.grid_sample(
                cd, grid, align_corners=False, mode="nearest", padding_mode="border"
            ).reshape(B, V, H, W)
            cv = ctx_valid[:, s][:, None]
            cv_s = (
                Fn.grid_sample(cv, grid, align_corners=False, mode="nearest", padding_mode="border").reshape(
                    B, V, H, W
                )
                > 0.5
            )
            consistent = (torch.abs(r - cd_s) <= (abs_tol + rel_tol * r)) & cv_s & (cd_s > 0)
            covis = covis | consistent
        # An RGB-only view cannot establish occlusion. Use the same fallback
        # as the pinhole and mixed-projection paths for those view pairs.
        context_has_depth = ((ctx_valid > 0) & (cdist > 0)).flatten(1).any(dim=1)
        pair_has_depth = context_has_depth[:, None] & tgt_valid.flatten(2).any(dim=2)
        return (covis & tgt_valid) | ~pair_has_depth[..., None, None]

    def _render_pano(self, splats, pano_viewmats, gt_colors_pano, gt_dist_pano, valid_masks_pano):
        """Cube-face render + GT face cut for one pano batch.

        Returns rendered_colors, rendered_depths, rendered_alphas,
        gt_colors_faces, gt_depths_faces, valid_masks_faces — all reshaped to
        ``[B, (S+V)*6, F, F, ...]`` (faces flattened into the view dim).
        """
        F = self.pano_face_size
        fov = self.pano_face_fov_deg
        B, N_v = pano_viewmats.shape[:2]  # N_v = S + V pano views

        # Chunk by 1 pano view to keep peak memory comparable to pinhole
        # chunk_size=4 (1 pano = 6 face renders -> ~6x heavier per call).
        rc_list, rd_list, ra_list = [], [], []
        chunk = 1
        for i in range(0, N_v, chunk):
            end = min(i + chunk, N_v)
            vm_chunk = pano_viewmats[:, i:end]  # [B, c, 4, 4]
            rc, rd, ra = self.rasterizer.rasterize_cubemap_batches(
                splats["means"],
                splats["quats"],
                splats["scales"],
                splats["opacities"],
                splats["sh"] if "sh" in splats else splats["colors"],
                vm_chunk.detach(),
                face_size=F,
                fov_deg=fov,
                sh_degree=(self.sh_degree if "sh" in splats else None),
            )
            # rc/rd/ra: [B, c, 6, F, F, {3,1,1}]
            rc_list.append(rc.reshape(B, (end - i) * 6, F, F, 3))
            rd_list.append(rd.reshape(B, (end - i) * 6, F, F, 1))
            ra_list.append(ra.reshape(B, (end - i) * 6, F, F, 1))
        rendered_colors = torch.cat(rc_list, dim=1)  # [B, N_v*6, F, F, 3]
        rendered_depths = torch.cat(rd_list, dim=1)
        rendered_alphas = torch.cat(ra_list, dim=1)

        # ---- GT face cut ---------------------------------------------------
        # equirect_to_faces expects [..., C, H, W] and returns [..., 6, C, F, F]
        gt_colors_chw = gt_colors_pano.permute(0, 1, 4, 2, 3)  # [B, N_v, 3, H, W]
        gt_colors_faces = equirect_to_faces(gt_colors_chw, F, fov, mode="bilinear")
        # [B, N_v, 6, 3, F, F] -> [B, N_v*6, F, F, 3]
        gt_colors_faces = gt_colors_faces.permute(0, 1, 2, 4, 5, 3).reshape(B, N_v * 6, F, F, 3)

        if valid_masks_pano is not None:
            valid_chw = valid_masks_pano.unsqueeze(2).float()  # [B, N_v, 1, H, W]
            valid_faces = equirect_to_faces(valid_chw, F, fov, mode="nearest")
            # [B, N_v, 6, 1, F, F] -> [B, N_v*6, F, F]
            valid_faces = valid_faces.squeeze(-3).reshape(B, N_v * 6, F, F) > 0.5
        else:
            valid_faces = torch.ones(B, N_v * 6, F, F, device=rendered_colors.device, dtype=torch.bool)

        if gt_dist_pano is not None:
            dist_chw = gt_dist_pano.unsqueeze(2)  # [B, N_v, 1, H, W]
            dist_faces = equirect_to_faces(dist_chw, F, fov, mode="nearest")
            # [B, N_v, 6, 1, F, F] -> [B, N_v, 6, F, F]
            dist_faces = dist_faces.squeeze(-3)
            # along-ray distance -> face-cam z-depth via ray.z
            ray_z = _face_ray_z(F, fov, rendered_colors.device, dist_faces.dtype)  # [F, F]
            z_faces = dist_faces * ray_z[None, None, None]  # [B, N_v, 6, F, F]
            gt_depths_faces = z_faces.reshape(B, N_v * 6, F, F)
        else:
            gt_depths_faces = None

        return (
            rendered_colors,
            rendered_depths,
            rendered_alphas,
            gt_colors_faces,
            gt_depths_faces,
            valid_faces,
        )
