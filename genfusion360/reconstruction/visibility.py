# Modified for GenFusion360. See licenses/.
"""Visibility masking for the panoramic memory, using real observations only."""

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def observed_support(points, poses, intrinsics, ranges, valid, *, relative_tolerance=0.05, chunk=131072):
    """Number of real views that support each point's position and depth.

    Requires positive z, an interior pixel, a valid 3x3 neighborhood, no >10%
    local depth jump, and a matching range. Occluded AND floating foreground
    points are rejected, not just points outside the camera frustum.
    """
    h, w = ranges.shape[-2:]
    if poses.shape != (len(ranges), 4, 4) or intrinsics.shape != (len(ranges), 3, 3):
        raise ValueError("Observation camera/depth shapes disagree")
    valid = valid.bool() & torch.isfinite(ranges) & (ranges > 0)
    safe = torch.where(valid, ranges, torch.zeros_like(ranges)).float()[:, None]
    interior = F.avg_pool2d(valid[:, None].float(), 3, 1, 1) > 0.999
    low = -F.max_pool2d(-safe, 3, 1, 1)
    high = F.max_pool2d(safe, 3, 1, 1)
    reliable = interior & ((high - low) <= 0.10 * safe.clamp_min(1e-8))
    count = torch.zeros(len(points), device=points.device, dtype=torch.int16)
    for start in range(0, len(points), chunk):
        pts = points[start : start + chunk].float()
        tally = torch.zeros(len(pts), device=pts.device, dtype=torch.int16)
        for i, (pose, k) in enumerate(zip(poses, intrinsics)):
            camera = (pts - pose[:3, 3]) @ pose[:3, :3]
            z = camera[:, 2]
            uv = camera @ k.T
            uv = uv[:, :2] / z[:, None].clamp_min(1e-8)
            grid = torch.stack([2 * uv[:, 0] / w - 1, 2 * uv[:, 1] / h - 1], -1)[None, None]
            depth = F.grid_sample(safe[i : i + 1], grid, mode="nearest", align_corners=False)[0, 0, 0]
            good = (
                F.grid_sample(reliable[i : i + 1].float(), grid, mode="nearest", align_corners=False)[0, 0, 0]
                > 0.5
            )
            distance = camera.norm(dim=-1)
            inside = (
                (z > 0) & (uv[:, 0] >= 1.5) & (uv[:, 0] < w - 1.5) & (uv[:, 1] >= 1.5) & (uv[:, 1] < h - 1.5)
            )
            match = (distance - depth).abs() <= relative_tolerance * depth.clamp_min(1e-8)
            tally += (inside & good & match & torch.isfinite(pts).all(-1)).short()
        count[start : start + len(pts)] = tally
    return count


def cube_rotations():
    faces = [
        ([0, 0, 1], [0, 1, 0]),
        ([1, 0, 0], [0, 1, 0]),
        ([0, 0, -1], [0, 1, 0]),
        ([-1, 0, 0], [0, 1, 0]),
        ([0, 1, 0], [0, 0, -1]),
        ([0, -1, 0], [0, 0, 1]),
    ]
    return [np.stack([np.cross(down, forward), down, forward], -1).astype(float) for forward, down in faces]


def render_panorama(splats, pose, height=480, width=960):
    from gsplat import rasterization

    device = splats["means"].device
    size = height
    y, x = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    lon = ((x + 0.5) / width - 0.5) * 2 * np.pi
    lat = ((y + 0.5) / height - 0.5) * np.pi
    rays = torch.stack([lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()], -1)
    rotations = [torch.tensor(r, device=device, dtype=torch.float32) for r in cube_rotations()]
    local = [rays @ r for r in rotations]
    face = torch.stack([r[..., 2] for r in local]).argmax(0)
    result = torch.zeros((height, width, 5), device=device)
    if not len(splats["means"]):
        return result.cpu().numpy()
    fy, fx = torch.meshgrid(
        torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij"
    )
    ray_norm = torch.sqrt(
        1 + ((fx + 0.5 - size / 2) / (size / 2)) ** 2 + ((fy + 0.5 - size / 2) / (size / 2)) ** 2
    )
    K = torch.tensor([[[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1]]], device=device)
    for j, rotation in enumerate(rotations):
        camera = torch.as_tensor(pose, device=device, dtype=torch.float32).clone()
        camera[:3, :3] = camera[:3, :3] @ rotation
        color, alpha, _ = rasterization(
            **splats,
            viewmats=torch.linalg.inv(camera)[None],
            Ks=K,
            width=size,
            height=size,
            sh_degree=1,
            packed=True,
            render_mode="RGB+ED",
            near_plane=0.001,
            far_plane=10000.0,
        )
        grid = (local[j][..., :2] / local[j][..., 2:].clamp_min(1e-6)).clamp(-2, 2)[None]
        channels = [color[..., :3], alpha]
        channels.append(color[..., 3:4] * ray_norm[None, :, :, None])
        pixels = F.grid_sample(
            torch.cat(channels, -1).permute(0, 3, 1, 2), grid, align_corners=False, padding_mode="border"
        )[0].permute(1, 2, 0)
        result[face == j] = pixels[face == j]
    return result.cpu().numpy()


def real_observations(splats, poses, intrinsics, height, width):
    """Independent real-only GS depth; memory never supplies its own evidence."""
    from gsplat import rasterization

    device = splats["means"].device
    poses = torch.as_tensor(poses, device=device, dtype=torch.float32)
    ks = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    pix = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], -1)
    ranges = []
    valid = []
    for pose, K in zip(poses, ks):
        color, alpha, _ = rasterization(
            **splats,
            viewmats=torch.linalg.inv(pose)[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=1,
            packed=True,
            render_mode="RGB+ED",
            near_plane=0.001,
            far_plane=10000.0,
        )
        depth = color[0, ..., 3] * (pix @ torch.linalg.inv(K).T).norm(dim=-1)
        ranges.append(depth)
        valid.append((alpha[0, ..., 0] > 0.5) & torch.isfinite(depth) & (depth > 0))
    return dict(poses=poses, intrinsics=ks, ranges=torch.stack(ranges), valid=torch.stack(valid))


def panorama_points(depth, pose):
    h, w = depth.shape
    y, x = np.mgrid[:h, :w]
    lon = ((x + 0.5) / w - 0.5) * 2 * np.pi
    lat = ((y + 0.5) / h - 0.5) * np.pi
    rays = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    pose = np.asarray(pose)
    return (rays * depth[..., None]) @ pose[:3, :3].T + pose[:3, 3]


@torch.no_grad()
def memory_condition(splats, inputs, targets, sample):
    """Reject geometry with inconsistent range in every supporting photo."""
    images, poses, k, models = inputs
    if (models != 1).any() or any(not t.erp for t in targets):
        raise ValueError("Memory uses pinhole observations and panoramic targets")
    h, w = images.shape[-2:]
    scene = {("colors" if key == "sh" else key): v for key, v in splats.items() if key != "sigma"}
    k = k.clone()
    k[:, :2] *= 0.5
    observed = real_observations(scene, poses, k, h // 2, w // 2)
    height, width = sample["frames"].shape[1:3]
    for idx, view in zip(np.flatnonzero(~sample["is_source"]), targets):
        pixels = render_panorama(scene, view.pose, height, width)
        depth = pixels[..., 4]
        pts = panorama_points(depth, view.pose)
        pts = torch.as_tensor(pts.reshape(-1, 3), device=images.device, dtype=torch.float32)
        supported = observed_support(pts, **observed).reshape(height, width) > 0
        keep = supported.cpu().numpy() & (pixels[..., 3] > 0.5) & np.isfinite(pixels).all(-1) & (depth > 0)
        rgb = (np.nan_to_num(pixels[..., :3]).clip(0, 1) * 255 + 0.5).astype(np.uint8)
        sample["render_rgb"][idx] = np.where(keep[..., None], rgb, 0)
        sample["render_conf"][idx] = np.where(keep, pixels[..., 3].clip(0, 1), 0)
    sample["render_ok"] = True
