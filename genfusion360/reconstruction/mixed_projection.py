# Modified for GenFusion360. See licenses/.
"""Mixed-view operations for the DVLT DPT / source-window Gaussian decoder.

There is one scene, one joint DVLT forward and one anchor/attention pool.
Only camera-dependent image operations are dispatched per projection.
"""

import torch
import torch.nn.functional as F

from genfusion360.reconstruction.dvlt.rays import compute_world_rays
from genfusion360.reconstruction.equirect import equirect_to_faces
from genfusion360.reconstruction.view_cameras import (
    ViewCameras,
    camera_models,
    resize_intrinsics,
)

from .confidence import render_residual
from .rasterization import _face_ray_z, _pano_to_face_cams


def mixed_anchor_windows(model, dpt, images, src, cent, radius, poses, cameras, normal):
    """Reuse the two exact window implementations, scatter into anchor order."""
    A = src.numel()
    H, W = images.shape[-2:]
    source_view = src.clamp_min(0) // (H * W)
    embedding = None
    layout = {}
    for pano in (True, False):
        vi = torch.where(cameras.equirect == pano)[0]
        if not vi.numel():
            continue
        ai = torch.where(cameras.equirect[source_view] == pano)[0]
        if not ai.numel():
            continue
        inverse = torch.empty(images.shape[0], dtype=torch.long, device=src.device)
        inverse[vi] = torch.arange(vi.numel(), device=src.device)
        local_src = inverse[source_view[ai]] * H * W + src[ai].clamp_min(0) % (H * W)
        local_src = torch.where(src[ai] >= 0, local_src, -1)
        emb, lay = model._anchor_patch_features(
            dpt[vi],
            images[vi],
            local_src,
            cent[ai],
            radius[ai],
            poses[vi],
            None if pano else cameras.intrinsics[vi],
            normal=normal[ai],
        )
        if embedding is None:
            embedding = emb.new_zeros(A, emb.shape[-1])
        embedding = embedding.index_copy(0, ai, emb)
        for key, value in lay.items():
            if key == "source_view":
                value = vi[value]
            if key not in layout:
                layout[key] = value.new_zeros((A, *value.shape[1:]))
            layout[key] = layout[key].index_copy(0, ai, value)
    return embedding, layout


@torch.no_grad()
def mixed_covisibility(model, views, S):
    """GT target points visible in any context, with per-camera projection.

    Missing target/context depth cannot establish occlusion: retain RGB
    supervision in that case (HM3D is RGB+pose only).
    """
    images = views["img"]
    B, V, _, H, W = images.shape
    models = camera_models(views)
    Ks = views["camera_intrs"][..., :3, :3].float().clone()
    Ks[models == 2] = torch.eye(3, device=images.device)
    rays = compute_world_rays(views["camera_poses"].float(), Ks, H, W, models)
    result = torch.ones(B, V - S, H, W, device=images.device, dtype=torch.bool)
    for b in range(B):
        depth = views["depthmap"][b, :S].float()
        valid = views["valid_mask"][b, :S].bool() & (depth > 0)
        if not valid.any():
            continue
        cameras = ViewCameras(Ks[b, :S], models[b, :S] == 2)
        for v in range(S, V):
            td = views["depthmap"][b, v].float()
            known = td > 0
            if not known.any():
                continue
            pts = rays[b, v, ..., 3:] + rays[b, v, ..., :3] * td[..., None]
            parts = []
            for p in pts.reshape(-1, 3).split(65536):
                grid, dist, frustum = model._project(p, views["camera_poses"][b, :S], cameras, H, W)
                d = F.grid_sample(
                    depth[:, None], grid, mode="nearest", align_corners=False, padding_mode="border"
                )[:, 0, :, 0]
                ok = (
                    F.grid_sample(
                        valid[:, None].float(),
                        grid,
                        mode="nearest",
                        align_corners=False,
                        padding_mode="border",
                    )[:, 0, :, 0]
                    > 0.5
                )
                parts.append((ok & frustum & ((d - dist).abs() < 0.1 + 0.02 * dist)).any(0))
            result[b, v - S] = torch.cat(parts).reshape(H, W) | ~known
    return result


def render_mixed_supervision(model, splats, views, S):
    """ERP -> six faces, pinhole -> one resized camera, same square raster.

    Pack context and target slots separately, padding only the view axis
    when samples have different camera counts. Padded slots have false
    validity and are never rendered. Depth is z-depth in every render slot.
    """
    images = views["img"]
    B, V, _, H, W = images.shape
    models = camera_models(views)
    Fs = model.gs_renderer.pano_face_size
    fov = model.gs_renderer.pano_face_fov_deg
    covis = mixed_covisibility(model, views, S) if model.pano_covis_mask else None
    synth = views["is_synthetic"].reshape(B)
    records = []
    for b in range(B):
        segments = [[], []]
        for v in range(V):
            pano = bool(models[b, v] == 2)
            pose = views["camera_poses"][b, v].float()
            rgb = images[b, v].float()
            depth = views["depthmap"][b, v].float()
            mask = views["valid_mask"][b, v].bool().clone()
            if v < S and pano:
                mask = mask.any(-1, keepdim=True).expand_as(mask)
            disocc = torch.zeros_like(mask)
            if v >= S and covis is not None and bool(synth[b]):
                disocc = mask & ~covis[b, v - S]
                mask = mask & covis[b, v - S]
            if pano:
                pc, K = _pano_to_face_cams(pose, Fs, fov)
                gc = equirect_to_faces(rgb, Fs, fov).permute(0, 2, 3, 1)
                gd = equirect_to_faces(depth[None], Fs, fov, mode="nearest")[:, 0]
                gd = gd * _face_ray_z(Fs, fov, images.device, gd.dtype)
                vm = equirect_to_faces(mask[None].float(), Fs, fov, mode="nearest")[:, 0] > 0.5
                dm = equirect_to_faces(disocc[None].float(), Fs, fov, mode="nearest")[:, 0] > 0.5
                intr = K[None].expand(6, -1, -1)
            else:
                pc = pose[None]
                intr = resize_intrinsics(views["camera_intrs"][b, v, :3, :3].float(), (H, W), (Fs, Fs))[None]
                gc = F.interpolate(rgb[None], (Fs, Fs), mode="bilinear", align_corners=False).permute(
                    0, 2, 3, 1
                )
                gd = F.interpolate(depth[None, None], (Fs, Fs), mode="nearest")[:, 0]
                gd = gd * model._pinhole_ray_grid(intr, Fs, Fs)[..., 2]
                vm = F.interpolate(mask[None, None].float(), (Fs, Fs), mode="nearest")[:, 0] > 0.5
                dm = F.interpolate(disocc[None, None].float(), (Fs, Fs), mode="nearest")[:, 0] > 0.5
            segments[int(v >= S)].append((pc, intr, gc, gd, vm, dm))
        records.append(segments)

    def count(segment):
        return sum(x[0].shape[0] for x in segment)

    C = max(count(r[0]) for r in records)
    T = max(count(r[1]) for r in records)
    outputs = []
    sigma_outputs = []
    present = torch.zeros(B, C + T, dtype=torch.bool, device=images.device)
    for b, record in enumerate(records):
        sf = {k: v[b : b + 1].float() for k, v in splats.items()}
        packed = []
        sigma_segments = []
        offset = 0
        for si, (segment, length) in enumerate(zip(record, (C, T))):
            values = [[] for _ in range(7)]
            sigmas = []
            for pc, K, gc, gd, vm, dm in segment:
                for j in range(pc.shape[0]):
                    args = [sf[k] for k in ("means", "quats", "scales", "opacities")]
                    rc, rd, ra = model.gs_renderer.rasterizer.rasterize_batches(
                        *args,
                        sf["sh"],
                        pc[None, j : j + 1].detach(),
                        K[None, j : j + 1].detach(),
                        width=Fs,
                        height=Fs,
                        sh_degree=model.gs_renderer.sh_degree,
                    )
                    for dst, val in zip(
                        values,
                        (rc[0], rd[0], ra[0], gc[j : j + 1], gd[j : j + 1], vm[j : j + 1], dm[j : j + 1]),
                    ):
                        dst.append(val)
                    if si == 1 and "sigma" in sf:
                        sig = sf["sigma"].reshape(1, -1, 1).expand(-1, -1, 3)
                        sc, _, _ = model.gs_renderer.rasterizer.rasterize_batches(
                            *[a.detach() for a in args],
                            sig,
                            pc[None, j : j + 1].detach(),
                            K[None, j : j + 1].detach(),
                            width=Fs,
                            height=Fs,
                            sh_degree=None,
                        )
                        sigmas.append(sc[0, ..., :1])
            n = count(segment)
            present[b, offset : offset + n] = True
            offset += length
            channels = (3, 1, 1, 3, None, None, None)
            padded = []
            for i, (vals, ch) in enumerate(zip(values, channels)):
                shape = (length - n, Fs, Fs) + (() if ch is None else (ch,))
                z = images.new_zeros(shape, dtype=torch.bool if i >= 5 else torch.float32)
                padded.append(torch.cat(vals + [z], 0))
            packed.append(padded)
            if si == 1 and "sigma" in sf:
                sigma_segments = torch.cat(sigmas + [images.new_zeros(length - n, Fs, Fs, 1)], 0)
        outputs.append([torch.cat([p[i] for p in packed], 0) for i in range(7)])
        if torch.is_tensor(sigma_segments):
            sigma_outputs.append(sigma_segments)
    rc, rd, ra, gc, gd, vm, dm = [torch.stack([o[i] for o in outputs]) for i in range(7)]
    cover = ra[:, C:, ..., 0] > 0.1
    vm[:, C:] &= cover
    dm[:, C:] &= cover
    result = dict(
        rendered_colors=rc,
        rendered_depths=rd,
        rendered_alphas=ra,
        gt_colors=gc,
        gt_depths=gd,
        valid_masks=vm,
        disocc_masks=dm,
        render_context_views=C,
        render_view_valid=present,
        render_mixed=True,
    )
    if sigma_outputs and T > 0:
        with torch.no_grad():
            residual = render_residual(
                rc[:, C:].float(), gc[:, C:].float(), model.confidence_residual_grad_weight
            )
            cm = (vm[:, C:] | dm[:, C:]) & (ra[:, C:, ..., 0] > model.confidence_alpha_thresh)
            if model.training and cm.any():
                model.confidence_head.update_sigma_ref(residual[cm].median())
        result.update(rendered_sigmas=torch.stack(sigma_outputs), conf_residual=residual, conf_masks=cm)
    return result
