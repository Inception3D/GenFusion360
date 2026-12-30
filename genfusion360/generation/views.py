"""Prepare camera-normalized conditioning and the clean target frames for training."""

from dataclasses import replace

import cv2
import numpy as np

from .rays import normalize_cameras_np

MAX_VIEWS = 20


def resize_view(view, h, w):
    """Map a view to the DiT canvas, applying the same affine to pinhole intrinsics."""
    view, image = view.landscape(view.read())
    src_h, src_w = image.shape[:2]
    scale = max(w / src_w, h / src_h)
    nw, nh = max(w, round(src_w * scale)), max(h, round(src_h * scale))
    interpolation = cv2.INTER_AREA if src_w > nw else cv2.INTER_LINEAR
    rgb = cv2.resize(image, (nw, nh), interpolation=interpolation)
    left, top = (nw - w) // 2, (nh - h) // 2
    rgb = rgb[top : top + h, left : left + w]
    if not view.erp:
        affine = np.array([[nw / src_w, 0, -left], [0, nh / src_h, -top], [0, 0, 1]])
        view = replace(view, k=affine @ view.k)
    return view, rgb


def pack_views(sources, targets, *, height=480, caption="", training=False, trajectory=False):
    """Reserve blank target images at inference even if the record contains ground truth."""
    n = len(sources) + len(targets)
    if not sources or not targets or n > MAX_VIEWS:
        raise ValueError(f"Provide sources and targets totaling at most {MAX_VIEWS} views. Received {n}.")
    if height % 16 or height < 32:
        raise ValueError("Generation height must be a multiple of 16 and at least 32 pixels")
    h, w = height, height * 2
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    is_source = np.arange(n) < len(sources)
    poses, intrinsics, erp = [], [], []
    for i, view in enumerate([*sources, *targets]):
        if is_source[i] or training:
            view, frames[i] = resize_view(view, h, w)
        if view.pose is None:
            raise ValueError("All views must be calibrated before packing")
        poses.append(view.pose)
        intrinsics.append(np.eye(3) if view.erp else view.k)
        erp.append(view.erp)
    c2w, scale = normalize_cameras_np(np.stack(poses), is_source, trajectory)
    sample = dict(
        frames=frames,
        K=np.stack(intrinsics).astype(np.float32),
        c2w=c2w,
        is_source=is_source,
        is_erp=np.array(erp),
        scale=scale,
        caption=caption,
        render_ok=False,
        render_rgb=np.zeros_like(frames),
        render_conf=np.zeros((n, h, w), dtype=np.float32),
    )
    if training:
        sample["valid"] = (frames.max(axis=-1) >= 8) | ~sample["is_erp"][:, None, None]
    return sample


def save_condition(path, sample):
    np.savez_compressed(path, **{key: value for key, value in sample.items() if key != "valid"})


def load_condition(path):
    keys = ("frames", "K", "c2w", "is_source", "is_erp", "render_rgb", "render_conf")
    with np.load(path, allow_pickle=False) as archive:
        sample = {key: archive[key] for key in keys}
        sample["caption"] = str(archive.get("caption", ""))
        sample["mode"] = str(archive.get("mode", "memory"))
        sample["render_ok"] = bool(archive.get("render_ok", True))
    frames = sample["frames"]
    n, h, w, c = frames.shape
    src = sample["is_source"]
    if (
        c != 3
        or n > MAX_VIEWS
        or w != 2 * h
        or h < 32
        or h % 16
        or frames.dtype != np.uint8
        or src.shape != (n,)
        or src.dtype != np.bool_
        or src.all()
        or not src.any()
        or sample["K"].shape != (n, 3, 3)
        or sample["c2w"].shape != (n, 4, 4)
        or sample["mode"] not in {"memory", "sparse", "trajectory"}
        or sample["is_erp"].dtype != np.bool_
        or sample["render_rgb"].dtype != np.uint8
        or sample["is_erp"].shape != (n,)
        or sample["render_rgb"].shape != frames.shape
        or sample["render_conf"].shape != (n, h, w)
    ):
        raise ValueError("Invalid condition archive. Create one with the prepare command.")
    if frames[~src].any():
        raise ValueError("Target images must be blank at inference")
    if not all(np.isfinite(sample[k]).all() for k in ("c2w", "K", "render_conf")):
        raise ValueError("Non-finite cameras or confidence")
    return sample
