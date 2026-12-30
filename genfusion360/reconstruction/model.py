"""Joint reconstruction. The detached geometry path is also used for head training."""

from pathlib import Path

import torch

from .checkpoint import GLOBAL3DGS, load_component
from .dvlt.model import DVLTModel
from .dvlt.rays import (
    compute_pixel_weights,
    compute_world_rays,
    equirectangular_rays_to_pose,
    rays_to_pose,
)
from .equirect import equirect_ray_grid_torch
from .export import similarity, unbatch
from .head import GaussianHead


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def load_geometry(path, device, *, conditioned=True, decode_chunk_size=1):
    """The frozen backbone in head training has no prior tokens."""
    net = DVLTModel(enable_cond=conditioned, decode_chunk_size=decode_chunk_size)
    state = load_component(path, "geometry")
    if not conditioned:
        priors = ("pose_embed.", "intr_embed.", "depth_embed.", "pose_null_token", "intr_null_token")
        state = {k: v for k, v in state.items() if not k.startswith(priors)}
    net.load_state_dict(state, strict=True)
    return net.to(device).eval()


def load_head(path, device, **settings):
    net = GaussianHead(**settings)
    net.load_state_dict(load_component(path, "gaussians"), strict=True)
    return net.to(device).eval()


def fit_cameras(rays, models):
    """Solve for OpenCV camera-to-world transforms in one shared frame."""
    b, s, h, w, _ = rays.shape
    pano = models == 2
    weights = compute_pixel_weights(models, h, dtype=rays.dtype).expand(b, s, h, w)
    poses = rays.new_empty((b, s, 4, 4))
    intr = torch.eye(3, device=rays.device).expand(b, s, 3, 3).clone()
    if pano.any():
        poses[pano] = equirectangular_rays_to_pose(rays[pano][None], weights[pano][None])[0]
    if (~pano).any():
        pin, k = rays_to_pose(rays[~pano][None], torch.ones_like(weights[~pano])[None], h, w, 14)
        poses[~pano], intr[~pano] = pin[0], k[0]
    return poses, intr


def baseline_scale(predicted, known):
    """A pure camera rotation leaves scene scale undetermined."""

    def spread(c2w):
        t = c2w[..., :3, 3]
        return (t - t.mean(dim=1, keepdim=True)).flatten(1).norm(dim=1)

    p, g = spread(predicted), spread(known)
    valid = (p > 1e-6) & (g > 1e-6) & torch.isfinite(p) & torch.isfinite(g)
    return torch.where(valid, g / p.clamp_min(1e-8), 1.0).view(-1, 1, 1, 1)


@torch.no_grad()
def frozen_geometry(net, views, n_context, *, min_dist=0.4):
    """Predict context features and unproject ranges using the supplied cameras."""
    rgb = views["img"][:, :n_context]
    h, w = rgb.shape[-2:]
    models = views["camera_model"][:, :n_context]
    poses = views["camera_poses"][:, :n_context].float()
    k = views["camera_intrs"][:, :n_context].float()
    flags = net._resolve_cond_flags((1, 0, 1), models)
    with autocast(rgb.device):
        priors = (
            net.build_priors({"extrinsics_c2w": views.get("prior_poses", poses), "intrinsics": k}, h, w, flags)
            if any(flags)
            else None
        )
        pred = net.forward_inference(rgb, models, priors, flags, return_features=True)
    with torch.autocast(rgb.device.type, enabled=False):
        estimated, _ = fit_cameras(pred["rays"].float(), models)
        depth = pred["depth"][..., 0].float() * baseline_scale(estimated, poses)
        pano = models == 2
        if pano.all() and "norm_factor" not in views:
            # The native panoramic renderer uses one shared ray grid for all cameras.
            rays = equirect_ray_grid_torch(h, w, poses.device, torch.float32)
            directions = torch.einsum("bvij,hwj->bvhwi", poses[..., :3, :3], rays)
            points = poses[:, :, None, None, :3, 3] + directions * depth[..., None]
        else:
            rays = compute_world_rays(poses, k, h, w, models)
            points = rays[..., 3:] + rays[..., :3] * depth[..., None]
        valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(points).all(dim=-1)
        if "norm_factor" in views or not pano.all():
            norm = views.get("norm_factor", torch.ones(len(rgb), device=rgb.device))
            norm = norm.reshape(len(rgb), -1)[:, 0, None, None, None]
            valid &= (depth > min_dist / norm) & (depth < 80.0 / norm)
        cut = round(h * 5 / 180)
        if cut:
            valid[:, :, :cut] &= ~pano[..., None, None]
            valid[:, :, -cut:] &= ~pano[..., None, None]
    if not valid.flatten(1).any(dim=1).all():
        raise ValueError("No valid 3D points. Check camera units and image overlap.")
    return points, depth, valid, pred["depth_conf"].float(), pred["features"]


class Reconstructor:
    """Load both parts once and reuse them across scenes."""

    def __init__(self, weights, device="cuda", *, mode="memory", anchors=None, geometry=None, gaussians=None):
        self.device = torch.device(device)
        self.mode = mode
        if mode == "memory":
            opts = dict(sampling="spatial_fps", camera_voxel_px=2.0, pano_only=False)
        elif mode in ("sparse", "sparse_final"):
            opts = dict(
                camera_voxel_px=1.0, grid_voxel_mult=4.0, certify=True, chunk_size=8192, knn_chunk=4096
            )
        elif mode == "training":
            opts = dict(chunk_size=8192, knn_chunk=4096)
        else:
            raise ValueError(f"Unknown reconstruction mode {mode!r}")
        self.min_dist = 0.4 if mode == "training" else 0.1
        budget = anchors or (262144 if mode in ("memory", "sparse_final") else 131072)
        checkpoint = Path(weights) / GLOBAL3DGS
        self.geometry = load_geometry(
            geometry or checkpoint,
            self.device,
            conditioned=mode != "sparse_final",
            decode_chunk_size=1 if mode == "memory" else 128,
        )
        self.head = load_head(gaussians or checkpoint, self.device, anchor_budget=budget, **opts)

    @torch.inference_mode()
    def estimate_cameras(self, images, models):
        with autocast(self.device):
            pred = self.geometry.forward_inference(images, models)
        poses, k = fit_cameras(pred["rays"].float(), models)
        poses = torch.linalg.inv(poses[:, :1]) @ poses
        if not torch.isfinite(poses).all() or not torch.isfinite(k).all():
            raise ValueError("Camera estimation failed. Use overlapping images or supply cameras.")
        return poses, k

    @torch.inference_mode()
    def __call__(self, images, poses, intrinsics, models, *, normalized=False):
        """Given a single set of views [V,3,H,W] in [0,1], return world-space Gaussians."""
        world = poses[0]
        relative = torch.linalg.inv(poses[:1]) @ poses
        views = dict(
            img=images[None],
            camera_poses=relative[None],
            camera_intrs=intrinsics[None],
            camera_model=models[None],
        )
        if self.mode == "sparse":
            # The paper renderer formed its pose prior on CPU before CUDA/TF32 alignment.
            cpu = poses.float().cpu()
            views["prior_poses"] = (torch.linalg.inv(cpu[:1]) @ cpu)[None].to(self.device)
        pts, depth, valid, conf, features = frozen_geometry(
            self.geometry, views, len(images), min_dist=self.min_dist
        )
        norm = pts[valid].norm(dim=-1).mean().clamp_min(1e-8)
        relative[:, :3, 3] /= norm
        with autocast(self.device):
            splats = self.head(views, (pts / norm, depth / norm, valid, conf, features))
        splats = unbatch(splats)
        if self.mode == "memory":
            sigma = splats["sigma"].reshape(-1)
            idx = torch.where(torch.isfinite(sigma) & (sigma >= 0))[0]
            idx = idx[torch.argsort(sigma[idx], stable=True)][: len(idx) - int(0.01 * len(idx))]
            splats = {k: v[idx] for k, v in splats.items()}
        if not normalized:
            splats = similarity(splats, world[:3, :3], world[:3, 3], norm)
        if not len(splats["means"]) or any(not v.isfinite().all() for v in splats.values()):
            raise ValueError("Invalid Gaussian reconstruction. Check the input views and cameras.")
        return (splats, norm) if normalized else splats
