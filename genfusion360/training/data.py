"""Sampling and preprocessing for pre-grouped, overlapping multi-view scenes."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from genfusion360.reconstruction.dvlt.rays import (
    compute_pixel_weights,
    compute_world_rays,
    perspective_z_depth_to_range,
)
from genfusion360.reconstruction.inputs import prepare_images
from genfusion360.scene import Scene


def records(path):
    """One JSON scene, a JSONL manifest, or a directory of scene JSON files."""
    path = Path(path)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    for item in files:
        with item.open() as f:
            entries = (
                (json.loads(line) for line in f if line.strip())
                if item.suffix == ".jsonl"
                else [json.load(f)]
            )
            for entry in entries:
                pool = "views" in entry
                if pool:
                    if "observations" in entry or "targets" in entry:
                        raise ValueError(f"Use either views or explicit observations and targets in {item}")
                    entry["observations"] = entry["views"]
                scene = Scene.parse(entry, item.parent)
                views = scene.observations + scene.targets
                if not scene.observations or len(views) < 2:
                    raise ValueError(f"Expected at least two views in {item}")
                if any(v.pose is None or v.image is None for v in views):
                    raise ValueError(f"Training needs posed RGB views, including targets in {item}")
                yield scene, pool


def sample_range(distribution, rng):
    label = rng.choices(list(distribution), weights=list(distribution.values()))[0]
    limits = str(label).split("-")
    return rng.randint(int(limits[0]), int(limits[-1]))


def sample_pool(scene, stage, cfg, rng):
    """A pool contains overlapping, calibrated views of a single scene."""
    frames = scene.observations
    n = len(frames)
    pano = any(v.erp for v in frames)
    if stage == "geometry":
        if pano:
            available = {count: p for count, p in cfg["erp_counts"].items() if count <= n}
            count = sample_range(available, rng)
        else:
            count = rng.randint(2, min(n, cfg["max_views"]))
        context = count
    elif stage == "gaussians":
        if pano:
            a, b = cfg["erp_context"]
            c, d = cfg["erp_target"]
            if n < a + c:
                raise ValueError(f"Panorama pools for the Gaussian head need at least {a + c} views")
            count = rng.randint(a + c, min(b + d, n))
            context = rng.randint(max(a, count - d), min(b, count - c))
        else:
            count = rng.randint(2, min(n, cfg["pinhole_max"]))
            context = count
            if count > 2 and rng.random() >= cfg["all_view_probability"]:
                candidates = list(range(max(2, count // 2), count))
                context = rng.choices(
                    candidates, weights=[(i + 1) ** cfg["pinhole_decay"] for i in range(len(candidates))]
                )[0]
    else:
        rule = cfg["erp" if pano else "pinhole"]
        context = min(n - 1, sample_range(rule["num_sources"], rng))
        count = min(n, cfg["max_views"], context + sample_range(rule["num_targets"], rng))
    order = rng.sample(frames, count)
    return replace(scene, observations=order[:context], targets=order[context:])


class SceneSampler:
    def __init__(self, path, stage, cfg):
        self.stage, self.cfg = stage, cfg
        groups = defaultdict(list)
        for scene, pool in records(path):
            if not pool and stage == "generator" and not scene.targets:
                raise ValueError("Generator training needs RGB targets or a pool of views")
            if stage == "geometry" and any(v.depth is None for v in scene.observations + scene.targets):
                raise ValueError("Geometry training requires a depth array for each view")
            kind = "erp" if any(v.erp for v in scene.observations + scene.targets) else "pinhole"
            groups[(kind, scene.dataset)].append((scene, pool))
        if not groups:
            raise ValueError(f"No training scenes found at {path}")
        self.groups = list(groups.values())
        if stage == "generator":
            raw = {k: cfg[k[0]]["weights"].get(k[1], 1.0) for k in groups}
            totals = defaultdict(float)
            for (kind, name), weight in raw.items():
                totals[kind] += weight
            self.weights = [cfg["kind_shares"][k[0]] * raw[k] / totals[k[0]] for k in groups]
        else:
            self.weights = [len(v) * cfg["repeat_factors"].get(k[1], 1.0) for k, v in groups.items()]

    def draw(self, rng):
        group = rng.choices(self.groups, weights=self.weights)[0]
        scene, pool = rng.choice(group)
        if pool:
            return sample_pool(scene, self.stage, self.cfg, rng)
        return scene


def load_depth(view, shape, affine, output_hw, k):
    """Mirror the RGB crop before converting optical-axis depth to radial range."""
    if view.depth is None:
        return torch.zeros(output_hw), torch.ones(output_hw, dtype=torch.bool)
    array = np.load(view.depth, allow_pickle=False)
    if array.shape != shape:
        raise ValueError(f"{view.depth} must have shape {shape}, got {array.shape}")
    left, top = np.rint(-affine[:2, 2] / affine.diagonal()[:2]).astype(int)
    h, w = output_hw
    crop_h, crop_w = round(h / affine[1, 1]), round(w / affine[0, 0])
    crop = np.ascontiguousarray(array[top : top + crop_h, left : left + crop_w], dtype=np.float32)
    d = F.interpolate(torch.from_numpy(crop)[None, None], size=(h, w), mode="nearest")[0, 0]
    if view.z_depth:
        d = perspective_z_depth_to_range(d, k)
    valid = torch.isfinite(d) & (d > 0)
    return torch.where(valid, d, 0.0), valid


def augment(rgb, geometry, pano):
    if not geometry and pano:
        return rgb
    jitter = (0.3, 0.4, 0.2, 0.1) if geometry else (0.5, 0.5, 0.5, 0.1)
    ops = [
        transforms.RandomApply([transforms.ColorJitter(*jitter)], p=0.9),
        transforms.RandomGrayscale(p=0.05),
    ]
    if geometry:
        ops.append(transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.05))
    transform = transforms.Compose(ops)
    if geometry and not pano:
        return torch.stack([transform(frame) for frame in rgb])
    return transform(rgb)


def reconstruction_batch(scene, stage, side, device, *, training=True):
    """One scene per rank, with context views before any supervised targets."""
    views = scene.observations + scene.targets
    images = [v.read() for v in views]
    pano = any(v.erp for v in views)
    rgb, ks, affines = prepare_images(images, [v.k for v in views], erp=pano, side=side)
    geometry = stage == "geometry"
    if training:
        rgb[0] = augment(rgb[0], geometry, pano)
    k = torch.from_numpy(ks).float()
    depths, masks = zip(
        *(
            load_depth(v, im.shape[:2], a, rgb.shape[-2:], intr)
            for v, im, a, intr in zip(views, images, affines, k)
        )
    )
    depth = torch.stack(depths)[None].to(device)
    valid = torch.stack(masks)[None].to(device)
    if geometry and not valid.flatten(2).any(dim=-1).all():
        raise ValueError("Each geometry view needs valid depth")
    poses = torch.as_tensor(np.stack([v.pose for v in views]), device=device, dtype=torch.float32)[None]
    poses = torch.linalg.inv(poses[:, :1]) @ poses
    k = k[None].to(device)
    models = torch.tensor([[2 if v.erp else 1 for v in views]], device=device)
    h, w = rgb.shape[-2:]
    area = compute_pixel_weights(models, h, dtype=depth.dtype)
    rays = compute_world_rays(poses, k, h, w, models)
    points = rays[..., 3:] + rays[..., :3] * depth[..., None]
    weights = area * valid * (depth > 0)
    if weights.sum() > 0:
        scale = (points.norm(dim=-1) * weights).sum() / weights.sum()
    else:
        scale = poses[:, 1:, :3, 3].norm(dim=-1).mean()
    scale = scale.clamp(1e-3, 1e3)
    poses[..., :3, 3] /= scale
    rays[..., 3:] /= scale
    synthetic = torch.tensor([[scene.synthetic]], device=device, dtype=torch.bool)
    if geometry:
        return dict(
            images=rgb.to(device),
            camera_model=models,
            extrinsics_c2w=poses,
            intrinsics=k,
            depths=depth / scale,
            point_masks=valid,
            world_points=points / scale,
            world_rays=rays,
            pixel_weights=area,
            is_synthetic=synthetic,
        )
    return dict(
        img=rgb.to(device),
        camera_model=models,
        camera_poses=poses,
        camera_intrs=k,
        depthmap=depth / scale,
        pts3d=points / scale,
        valid_mask=valid,
        norm_factor=scale.reshape(1),
        is_target=torch.arange(len(views), device=device)[None] >= len(scene.observations),
        is_synthetic=synthetic if pano else torch.ones_like(synthetic),
        dataset=scene.dataset,
    )
