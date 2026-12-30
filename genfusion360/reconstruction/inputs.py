# Modified for GenFusion360. See licenses/.
"""Photographs and panoramas in the coordinate system of the geometry network."""

from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F


def prepare_images(images, K=None, erp=False, side=504):
    """Aspect-preserving center crop, matching the training reader's pinhole path.

    One batch needs a common patch-aligned shape. Crop differing aspect ratios,
    rather than stretching the photographs or inventing geometry in padding.
    Return the original-pixel -> model-pixel affine for predicted intrinsics.
    """
    if side < 56 or side % 14:
        raise ValueError("The input side must be at least 56 pixels and divisible by 14")
    if erp:
        h, w = side, 2 * side
    else:
        aspect = float(np.median([im.shape[0] / im.shape[1] for im in images]))
        if aspect <= 1:
            h, w = max(28, min(side, round(side * aspect / 14) * 14)), side
        else:
            h, w = side, max(28, min(side, round(side / aspect / 14) * 14))
    tensors = []
    ks = []
    transforms = []
    for i, im in enumerate(images):
        ih, iw = im.shape[:2]
        crop_h, crop_w = ih, iw
        is_pano = erp and (K is None or K[i] is None)
        if not is_pano:
            if ih / iw > h / w:
                crop_h = max(1, round(iw * h / w))
            else:
                crop_w = max(1, round(ih * w / h))
        top, left = (ih - crop_h) // 2, (iw - crop_w) // 2
        crop = im[top : top + crop_h, left : left + crop_w]
        tensors.append(
            F.interpolate(
                torch.from_numpy(crop.copy()).permute(2, 0, 1)[None].float() / 255,
                (h, w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
        )
        sx, sy = w / crop_w, h / crop_h
        transform = np.array([[sx, 0, -left * sx], [0, sy, -top * sy], [0, 0, 1.0]])
        k = np.eye(3) if K is None or K[i] is None else np.array(K[i]).copy()
        if K is not None and not is_pano:
            k = transform @ k
        ks.append(k)
        transforms.append(transform)
    return torch.stack(tensors)[None], np.array(ks), np.array(transforms)


def calibrated_views(net, views, side=504):
    """Keep original pixel coordinates for the scene file, including estimated intrinsics."""
    if not views:
        raise ValueError("At least one observation is required")
    missing = [v.pose is None for v in views]
    if not any(missing):
        return views
    if not all(missing) or len({v.erp for v in views}) != 1:
        raise ValueError("Supply all cameras or estimate them jointly for one projection type")
    pano = views[0].erp
    images, _, affine = prepare_images([v.read() for v in views], erp=pano, side=side)
    models = torch.full((1, len(views)), 2 if pano else 1, device=net.device, dtype=torch.long)
    poses, k = net.estimate_cameras(images.to(net.device), models)
    k = np.linalg.inv(affine) @ k[0].cpu().numpy()
    return [
        replace(v, pose=p, k=None if pano else cal) for v, p, cal in zip(views, poses[0].cpu().numpy(), k)
    ]


def sparse_panorama(view, side):
    """The sparse experiment reconstructed JPEG-95 frames resized in signed RGB space."""
    from io import BytesIO

    import cv2
    from PIL import Image

    pixels = view.read()
    if view.image.suffix.lower() not in {".jpeg", ".jpg"}:
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
        if not ok:
            raise ValueError("Could not encode a sparse panorama")
        with Image.open(BytesIO(encoded.tobytes())) as image:
            pixels = np.array(image.convert("RGB"))
    signed = torch.from_numpy(pixels).permute(2, 0, 1).float() / 127.5 - 1
    signed = F.interpolate(
        signed[None], (side, 2 * side), mode="bilinear", align_corners=False, antialias=True
    )
    return ((signed[0] + 1) * 0.5).clamp(0, 1)


def reconstruction_inputs(views, device, side=504, *, sparse=False):
    if sparse and all(v.erp for v in views):
        rgb = torch.stack([sparse_panorama(v, side) for v in views])
        poses = torch.as_tensor(np.stack([v.pose for v in views]), dtype=torch.float32, device=device)
        intr = torch.eye(3, device=device).expand(len(views), 3, 3)
        models = torch.full((len(views),), 2, dtype=torch.long, device=device)
        return rgb.to(device), poses, intr, models
    rotated, images = zip(*(v.landscape(v.read()) for v in views))
    pano = any(v.erp for v in rotated)
    rgb, k, _ = prepare_images(images, [v.k for v in rotated], erp=pano, side=side)
    # Reproduce the signed RGB round trip used at the original renderer boundary.
    rgb = (((rgb * 2 - 1) + 1) * 0.5).clamp(0, 1)
    poses = np.stack([v.pose for v in rotated])
    models = torch.tensor([2 if v.erp else 1 for v in rotated], device=device)
    return (
        rgb[0].to(device),
        torch.as_tensor(poses, dtype=torch.float32, device=device),
        torch.as_tensor(k, dtype=torch.float32, device=device),
        models,
    )
