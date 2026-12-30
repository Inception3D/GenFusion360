# Modified for GenFusion360. See licenses/.
"""Explicit per-view projection metadata for mixed ERP/pinhole inputs.

Public batches carry ``camera_model[B,V]`` (1=pinhole, 2=ERP). Images in a
batch share H and W. Resizing a pinhole image also scales its intrinsics.
Mixed sets use ViewCameras to carry intrinsics and projection type together.
"""

from dataclasses import dataclass

import torch


def camera_models(views):
    B, V = views["img"].shape[:2]
    device = views["img"].device
    if "camera_model" in views:
        models = torch.as_tensor(views["camera_model"], device=device).long()
    else:
        flag = torch.as_tensor(views.get("equirect", False), device=device).bool()
        models = torch.where(flag.expand(B, V), 2, 1)
    if models.shape != (B, V) or not ((models == 1) | (models == 2)).all():
        raise ValueError("camera_model must be [B,V], with 1=pinhole or 2=ERP")
    return models


@dataclass(frozen=True)
class ViewCameras:
    intrinsics: torch.Tensor
    equirect: torch.Tensor

    def __post_init__(self):
        if self.intrinsics.shape != (self.equirect.numel(), 3, 3):
            raise ValueError("ViewCameras expects intrinsics[S,3,3], equirect[S]")


def resize_intrinsics(K, old_hw, new_hw):
    """Pixel-centre convention, matching interpolate(align_corners=False)."""
    h, w = old_hw
    nh, nw = new_hw
    result = K.clone()
    result[..., 0, :] *= nw / w
    result[..., 1, :] *= nh / h
    result[..., 0, 2] += 0.5 * (nw / w - 1)
    result[..., 1, 2] += 0.5 * (nh / h - 1)
    return result
