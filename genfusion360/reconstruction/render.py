"""Render target guidance for generator training and sparse reconstruction."""

import numpy as np
import torch
from torch.nn import functional as F

from .equirect import cube_faces_to_equirect


def render_view(head, splats, camera, k, erp, h, w):
    renderer = head.gs_renderer
    args = [splats[key][None] for key in ("means", "quats", "scales", "opacities", "sh")]
    opts = dict(sh_degree=renderer.sh_degree, extra_channels=splats["sigma"][None])
    if erp:
        out = renderer.rasterizer.rasterize_cubemap_batches(
            *args, camera[None, None], face_size=renderer.pano_face_size, **opts
        )
        faces = torch.cat([out[i][0, 0] for i in (0, 2, 3)], dim=-1).permute(0, 3, 1, 2)
        pixels = cube_faces_to_equirect(faces, h, w, mode="bilinear").permute(1, 2, 0)
        rgb, alpha, sigma = pixels[..., :3], pixels[..., 3], pixels[..., 4]
    else:
        out = renderer.rasterizer.rasterize_batches(*args, camera[None, None], k[None, None], w, h, **opts)
        rgb, alpha, sigma = out[0][0, 0], out[2][0, 0, ..., 0], out[3][0, 0, ..., 0]
    sigma = sigma / alpha.clamp_min(1e-3)
    conf = torch.exp(-sigma / float(head.confidence_head.sigma_ref.clamp_min(1e-6)))
    return rgb.clamp(0, 1), torch.where(alpha > 8 / 255, conf, 0.0).clamp(0, 1)


@torch.no_grad()
def render_condition(net, sample, *, side=504, max_inputs=12, max_erp_inputs=5):
    """Use the same source slots and coordinate frame for reconstruction and rendering."""
    src = np.flatnonzero(sample["is_source"])
    pano = sample["is_erp"][src]
    if pano.any() and not pano.all():
        # The training recipe omits renders for mixed-projection source sets.
        return
    erp = bool(pano.all())
    cap = min(max_inputs, max_erp_inputs) if erp else max_inputs
    if len(src) > cap:
        src = src[np.linspace(0, len(src) - 1, cap).round().astype(int)]
    h, w = sample["frames"].shape[1:3]
    poses = np.array(sample["c2w"], dtype=np.float64)
    poses[:, :3, 3] *= sample["scale"]
    shape = (side, 2 * side) if erp else (side // 2, side)
    rgb = torch.from_numpy(sample["frames"][src]).permute(0, 3, 1, 2).float() / 127.5 - 1
    if erp:
        rgb = ((rgb + 1) * 0.5).clamp(0, 1)
    images = F.interpolate(rgb, size=shape, mode="bilinear", align_corners=False, antialias=True)
    if not erp:
        images = ((images + 1) * 0.5).clamp(0, 1)
    k = torch.from_numpy(sample["K"]).to(net.device)
    intr = k[src].clone()
    if not erp:
        intr[:, 0] *= shape[1] / w
        intr[:, 1] *= shape[0] / h
    models = torch.full((len(src),), 2 if erp else 1, device=net.device, dtype=torch.long)
    c2w = torch.as_tensor(poses[src], dtype=torch.float32, device=net.device)
    splats, norm = net(images.to(net.device), c2w, intr, models, normalized=True)
    cameras = np.linalg.inv(poses[src[0]]) @ poses
    cameras[:, :3, 3] /= float(norm)
    cameras = torch.as_tensor(cameras, device=net.device, dtype=torch.float32)
    for i in np.flatnonzero(~sample["is_source"]):
        color, conf = render_view(net.head, splats, cameras[i], k[i], sample["is_erp"][i], h, w)
        sample["render_rgb"][i] = (color.cpu().numpy() * 255 + 0.5).astype(np.uint8)
        sample["render_conf"][i] = conf.cpu().numpy()
    sample["render_ok"] = True
