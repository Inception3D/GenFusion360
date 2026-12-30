"""Build covisibility graphs and a GenFusion360 training manifest from Gibson panoramas."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def unit_rays(height=128, width=256):
    """OpenCV camera rays at equirectangular pixel centers."""
    lon = ((np.arange(width) + 0.5) / width * 2 - 1) * np.pi
    lat = (0.5 - (np.arange(height) + 0.5) / height) * np.pi
    theta, phi = np.meshgrid(lon, lat)
    return np.stack(
        [np.cos(phi) * np.sin(theta), -np.sin(phi), np.cos(phi) * np.cos(theta)], axis=-1
    ).astype(np.float32)


def overlap(points, target, world_to_camera):
    """Fraction of valid source points supported by the target range map."""
    if not len(points):
        return 0.0
    x, y, z = (points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]).T
    h, w = target.shape
    u = (np.arctan2(x, z) / (2 * np.pi) + 0.5) * w - 0.5
    v = np.clip((np.arctan2(y, np.hypot(x, z)) / np.pi + 0.5) * h - 0.5, 0, h - 1)
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    dx, dy = (u - i).astype(np.float32), (v - j).astype(np.float32)
    # Wrap longitude at the seam. Renormalize the bilinear weights over valid samples.
    total = np.zeros_like(dx)
    mass = np.zeros_like(dx)
    count = np.zeros_like(i)
    for row, wy in [(j, 1 - dy), (np.minimum(j + 1, h - 1), dy)]:
        for col, wx in [(i, 1 - dx), (i + 1, dx)]:
            value = target[row, col % w]
            valid = value > 0
            weight = wx * wy * valid
            total += weight * value
            mass += weight
            count += valid
    observed = total / (mass + 1e-9)
    expected = np.sqrt(x * x + y * y + z * z)
    usable = (count >= 3) & (observed > 0.05) & (observed < 20)
    return np.mean(usable & (np.abs(expected - observed) < 0.1 * observed))


def covisibility(depths, poses):
    rays = unit_rays()
    inverse = np.linalg.inv(poses)
    centers = poses[:, :3, 3]
    scores = np.full((len(poses), len(poses)), np.nan, dtype=np.float32)
    for i, (depth, pose) in enumerate(zip(depths, poses)):
        valid = (depth > 0.05) & (depth < 20)
        local = rays[valid] * depth[valid, None]
        points = local @ pose[:3, :3].T + centers[i]
        for j in np.flatnonzero(np.linalg.norm(centers - centers[i], axis=1) <= 5):
            scores[i, j] = 1 if i == j else overlap(points, depths[j], inverse[j])
    return np.minimum(scores, scores.T)


def groups(scores):
    """Each pool must support any context/target split sampled by train.py."""
    seen = set()
    for seed in range(len(scores)):
        group = [seed]
        while len(group) < 5:
            weakest = np.nan_to_num(scores[group].min(axis=0), nan=-1)
            weakest[group] = -1
            best = int(weakest.argmax())
            if weakest[best] < 0.45:
                break
            group.append(best)
        key = tuple(sorted(group))
        if len(group) >= 3 and key not in seen:
            seen.add(key)
            yield group


def prepare(scene, output):
    pano = scene / "pano"
    dest = output / scene.name
    dest.mkdir(parents=True, exist_ok=True)
    views, ids, depths = [], [], []
    for path in sorted((pano / "points").glob("point_*.json")):
        entries = json.loads(path.read_text())
        matrix = next((r["camera_rt_matrix"] for r in entries if "camera_rt_matrix" in r), None)
        if matrix is None:
            raise ValueError(f"Missing camera_rt_matrix in {path}")
        pose = np.asarray(matrix, dtype=float) @ np.diag([1, -1, -1, 1])
        stem = path.stem + "_view_equirectangular_domain"
        rgb = pano / "rgb" / f"{stem}_rgb.png"
        mist = pano / "mist" / f"{stem}_mist.png"
        with Image.open(rgb) as image, Image.open(mist) as source:
            if image.size != source.size or image.width != 2 * image.height:
                raise ValueError(f"Expected matching 2:1 RGB and mist maps for {path}")
            # Use unmasked low-resolution ranges for the graph only.
            small = source.resize((256, 128), Image.Resampling.NEAREST)
            depths.append(np.asarray(small, dtype=np.float32) / 512)
            depth = np.asarray(source, dtype=np.float32) / 512
        # Mask unreliable polar rows in the full-resolution training ranges.
        lat = 90 - 180 * (np.arange(len(depth)) + 0.5) / len(depth)
        depth[np.abs(lat) > 70] = 0
        depth[depth <= 0.05] = 0
        view_id = path.stem.removeprefix("point_")
        ids.append(view_id)
        depth_path = dest / f"{view_id}.npy"
        np.save(depth_path, depth)
        views.append(
            {
                "image": os.path.relpath(rgb, output),
                "projection": "erp",
                "c2w": pose.tolist(),
                "depth": os.path.relpath(depth_path, output),
                "depth_type": "range",
            }
        )
    if not views:
        raise ValueError(f"No point metadata in {pano / 'points'}")
    scores = covisibility(depths, np.array([v["c2w"] for v in views]))
    np.savez(dest / "covisibility.npz", view_ids=ids, scores=scores)
    for group in groups(scores):
        yield dict(dataset=scene.parent.name + "_pano", synthetic=True, views=[views[i] for i in group])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Gibson tier folder, e.g. gibson_tiny")
    parser.add_argument("--scene", help="Process a single scene, e.g. Allensville")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    scenes = sorted(p.parent.parent for p in args.root.glob("*/pano/points") if p.is_dir())
    if args.scene:
        scenes = [s for s in scenes if s.name == args.scene]
    if not scenes:
        parser.error("No matching Gibson scenes with pano/points found")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "train.jsonl"
    records = []
    for scene in scenes:
        rows = [json.dumps(row, allow_nan=False) for row in prepare(scene, args.output)]
        print(f"{scene.name}  {len(rows)} training groups")
        records.extend(rows)
    if not records:
        parser.error("No groups of at least three covisible views found")
    manifest.write_text("\n".join(records) + "\n")
    print(f"Wrote {len(records)} groups to {manifest}")


if __name__ == "__main__":
    main()
