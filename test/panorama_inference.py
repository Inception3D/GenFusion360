"""Table 3 panorama inference utilities. Cubemap sampling adapted from PanSplat, see licenses/PanSplat.txt."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from PIL import Image

from genfusion360.reconstruction.checkpoint import GLOBAL3DGS, load_component
from genfusion360.reconstruction.head import GaussianHead
from genfusion360.reconstruction.model import autocast, fit_cameras, frozen_geometry

DVLT_H, DVLT_W = 504, 1008
SCALE = DVLT_W / 560


def dvlt_images(rgbs: list[np.ndarray], rolls: list[int]) -> torch.Tensor:
    """[1,S,3,504,1008] in [0,1], preprocessed like the DVLT pano pools' _prepare_erp_view."""
    out = []
    for rgb, shift in zip(rgbs, rolls):
        rgb = cv2.resize(rgb, (DVLT_W, DVLT_H), interpolation=cv2.INTER_AREA)
        shift_1008 = shift * 9 // 5
        if shift_1008 * 5 != shift * 9:
            raise ValueError(f"roll {shift}@560 is not an integer roll at 1008")
        out.append(np.roll(rgb, shift_1008, axis=1))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().div(255)[None]


def argus_grid_coords(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """DVLT-pixel (x, y) of every Argus cropped-grid pixel, each [196, 560]."""
    py = torch.arange(42, 42 + 196, device=device, dtype=torch.float64)
    px = torch.arange(560, device=device, dtype=torch.float64)
    yy, xx = torch.meshgrid(py, px, indexing="ij")
    return xx * SCALE - 0.5, yy * SCALE - 0.5


def sample_wrapped(field: torch.Tensor, x: torch.Tensor, y: torch.Tensor, mode: str) -> torch.Tensor:
    """Sample field [S,H,W,C] at DVLT pixel coords with horizontal wrap -> [S,h,w,C]."""
    S, H, W, C = field.shape
    padded = torch.cat([field[:, :, -1:], field, field[:, :, :1]], dim=2)  # x -> x + 1
    gx = (x + 1.0 + 0.5) / (W + 2) * 2.0 - 1.0
    gy = (y + 0.5) / H * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).to(field.dtype)[None].expand(S, -1, -1, -1)
    out = F.grid_sample(
        padded.permute(0, 3, 1, 2), grid, mode=mode, padding_mode="border", align_corners=False
    )
    return out.permute(0, 2, 3, 1)


def uv_grid(h, w, device):
    u, v = torch.meshgrid(
        torch.linspace(0.5 / w, 1 - 0.5 / w, w, device=device),
        torch.linspace(0.5 / h, 1 - 0.5 / h, h, device=device),
        indexing="xy",
    )
    return u, v


def erp_uv_grid(h, w, device):
    u, v = uv_grid(h, w, device)
    phi = u * 2 * np.pi - np.pi
    theta = -v * np.pi - np.pi / 2
    return phi, theta


def equirect_facetype(h, w):
    """
    0F 1R 2B 3L 4U 5D
    """
    tp = np.roll(np.arange(4).repeat(w // 4)[None, :].repeat(h, 0), 3 * w // 8, 1)

    # Prepare ceil mask
    mask = np.zeros((h, w // 4), bool)
    idx = np.linspace(-np.pi, np.pi, w // 4) / 4
    idx = h // 2 - np.round(np.arctan(np.cos(idx)) * h / np.pi).astype(int)
    for i, j in enumerate(idx):
        mask[:j, i] = 1
    mask = np.roll(np.concatenate([mask] * 4, 1), 3 * w // 8, 1)

    tp[mask] = 4
    tp[np.flip(mask, 0)] = 5

    return tp.astype(np.int32)


def cubmap_mapping(face_w, h, w):
    u, v = erp_uv_grid(h, w, "cpu")
    u = u.numpy()
    v = v.numpy()

    # Get face id to each pixel: 0F 1R 2B 3L 4U 5D
    tp = equirect_facetype(h, w)
    coor_x = np.zeros((h, w))
    coor_y = np.zeros((h, w))

    for i in range(4):
        mask = tp == i
        coor_x[mask] = 0.5 * np.tan(u[mask] - np.pi * i / 2)
        coor_y[mask] = -0.5 * np.tan(v[mask]) / np.cos(u[mask] - np.pi * i / 2)

    mask = tp == 4
    c = 0.5 * np.tan(np.pi / 2 - v[mask])
    coor_x[mask] = c * np.sin(u[mask])
    coor_y[mask] = c * np.cos(u[mask])

    mask = tp == 5
    c = 0.5 * np.tan(np.pi / 2 - np.abs(v[mask]))
    coor_x[mask] = c * np.sin(u[mask])
    coor_y[mask] = -c * np.cos(u[mask])

    # Final renormalize
    coor_x = (np.clip(coor_x, -0.5, 0.5) + 0.5) * face_w
    coor_y = (np.clip(coor_y, -0.5, 0.5) + 0.5) * face_w

    return tp, coor_x, coor_y


def sample_cubefaces(
    cube_faces,
    tp,
    coor_y,
    coor_x,
):
    pad_ud = torch.stack(
        [
            torch.stack([cube_faces[:, 5, :, 0, :], cube_faces[:, 4, :, -1, :]], -2),
            torch.stack([cube_faces[:, 5, :, :, -1], cube_faces[:, 4, :, :, -1].flip(-1)], -2),
            torch.stack([cube_faces[:, 5, :, -1, :].flip(-1), cube_faces[:, 4, :, 0, :].flip(-1)], -2),
            torch.stack([cube_faces[:, 5, :, :, 0].flip(-1), cube_faces[:, 4, :, :, 0]], -2),
            torch.stack([cube_faces[:, 0, :, 0, :], cube_faces[:, 2, :, 0, :].flip(-1)], -2),
            torch.stack([cube_faces[:, 2, :, -1, :].flip(-1), cube_faces[:, 0, :, -1, :]], -2),
        ],
        1,
    )
    cube_faces = torch.cat([cube_faces, pad_ud], -2)

    pad_lr = torch.stack(
        [
            torch.stack([cube_faces[:, 1, :, :, 0], cube_faces[:, 3, :, :, -1]], -1),
            torch.stack([cube_faces[:, 2, :, :, 0], cube_faces[:, 0, :, :, -1]], -1),
            torch.stack([cube_faces[:, 3, :, :, 0], cube_faces[:, 1, :, :, -1]], -1),
            torch.stack([cube_faces[:, 0, :, :, 0], cube_faces[:, 2, :, :, -1]], -1),
            F.pad(
                torch.stack([cube_faces[:, 1, :, 0, :].flip(-1), cube_faces[:, 3, :, 0, :]], -1),
                (0, 0, 1, 1),
                "constant",
                0,
            ),
            F.pad(
                torch.stack([cube_faces[:, 1, :, -2, :], cube_faces[:, 3, :, -2, :].flip(-1)], -1),
                (0, 0, 1, 1),
                "constant",
                0,
            ),
        ],
        1,
    )
    cube_faces = torch.cat([cube_faces, pad_lr], -1)
    cube_faces = torch.roll(cube_faces, 1, -1)
    cube_faces = torch.roll(cube_faces, 1, -2)

    b, face, _, face_h, face_w = cube_faces.shape
    cube_faces = rearrange(cube_faces, "b face c h w -> b c (face h) w")
    coor_x = (coor_x + 1) / face_w * 2 - 1
    coor_y = ((coor_y + 1 + tp * face_h) / face_h / face) * 2 - 1
    grid = torch.stack([coor_x, coor_y], -1)
    grid = grid.to(cube_faces.device)
    grid = repeat(grid, "h w i -> b h w i", b=b)
    pano = F.grid_sample(cube_faces, grid, mode="bilinear", align_corners=False)
    return pano


_map = None


def cube_cameras(poses):
    rs = torch.eye(4, device=poses.device).repeat(6, 1, 1)
    rs[:, :3, :3] = poses.new_tensor(
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
            [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
            [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
            [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
            [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        ]
    ).inverse()
    cameras = (poses[:, None] @ rs[None]).flatten(0, 1)
    K = poses.new_tensor([[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0, 1]]).repeat(len(cameras), 1, 1)
    return cameras, K


def stitch(cubes):
    global _map
    if _map is None:
        _map = [torch.tensor(x, dtype=torch.float32) for x in cubmap_mapping(256, 512, 1024)]
    tp, x, y = _map
    return sample_cubefaces(cubes.reshape(-1, 6, 3, 256, 256), tp, y, x)


class PanoramaHead(GaussianHead):
    """Refine the voxel grid in normalized coordinates to avoid padded anchors."""

    def _voxel_fps_anchors(self, m, *args):
        original = self.anchor_voxel
        try:
            for _ in range(10):
                count = len(torch.unique((m / self.anchor_voxel).floor().long(), dim=0))
                stride = max(1, (count + self.fps_cap - 1) // self.fps_cap)
                if (count + stride - 1) // stride >= self.anchor_budget:
                    result = super()._voxel_fps_anchors(m, *args)
                    if not result[3].all() or len(result[5].unique()) != self.anchor_budget:
                        raise ValueError("Padded panorama anchors")
                    return result
                self.anchor_voxel *= 0.5
            raise ValueError("Insufficient anchor candidates")
        finally:
            self.anchor_voxel = original


class PanoramaNVS:
    def __init__(self, geometry, weights, device):
        self.geometry = geometry
        self.device = device
        # Paper NVS used one attention batch for all 256k anchors.
        self.head = PanoramaHead(chunk_size=262144, knn_chunk=4096)
        self.head.fps_cap = 524288
        self.head.load_state_dict(load_component(weights / GLOBAL3DGS, "gaussians"))
        self.head.to(device).eval()

    def reconstruct(self, images, known):
        device = self.device
        models = torch.full((1, 2), 2, device=device, dtype=torch.long)
        if known is None:
            with autocast(device):
                rays = self.geometry.forward_inference(images, models)["rays"]
            estimated, _ = fit_cameras(rays.float(), models)
            poses = torch.linalg.inv(estimated[:, :1]) @ estimated
        else:
            poses = known[None].clone()
        baseline = float(poses[0, 1, :3, 3].norm())
        if not baseline > 1e-6:
            raise ValueError("Degenerate camera baseline")
        views = dict(
            img=images,
            camera_poses=poses,
            camera_model=models,
            camera_intrs=torch.eye(3, device=device).expand(1, 2, 3, 3),
            norm_factor=torch.ones(1, device=device),
        )
        pts, depth, valid, conf, features = frozen_geometry(self.geometry, views, 2, min_dist=0.1)
        area = torch.cos((torch.arange(504, device=device).float() + 0.5) / 504 * torch.pi - torch.pi / 2)
        weights = area[None, None, :, None] * valid.float()
        norm = ((pts.norm(dim=-1) * weights).sum() / weights.sum().clamp_min(1e-8)).clamp(0.001, 1000.0)
        poses[..., :3, 3] /= norm
        views["norm_factor"] = norm.reshape(1)
        with autocast(device):
            splats = self.head(views, (pts / norm, depth / norm, valid, conf, features))
        return (
            [splats[k].float() for k in ("means", "quats", "scales", "opacities", "sh")],
            float(norm),
            baseline,
        )

    def __call__(self, case):
        row = case.record
        posed = case.setting == "gt"
        seed = row["gt_seed" if posed else "seed"]
        torch.manual_seed(seed)
        np.random.seed(seed)
        frames = []
        for path in (row["images"][0], row["images"][-1]):
            with Image.open(case.root / path) as im:
                pixels = np.array(im.convert("RGB").resize((1024, 512), Image.Resampling.LANCZOS))
            frames.append(torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0)
        # Match the paper loader's contiguous NCHW batch before CUDA interpolation.
        # The channels-last kernel rounds differently and changes voxel selection.
        rgb = torch.stack(frames).to(self.device)
        images = F.interpolate(rgb, (504, 1008), mode="bilinear", align_corners=False)[None]
        gt = torch.tensor(row["c2w"], dtype=torch.float64)
        gt = (torch.linalg.inv(gt[0]) @ gt).float()
        gt = (torch.linalg.inv(gt[0]) @ gt).to(self.device)
        params, norm, baseline = self.reconstruct(images, gt[[0, -1]] if posed else None)
        # In RGB mode GT baseline length is used only for the evaluation cameras.
        factor = (1.0 if posed else baseline / float(gt[-1, :3, 3].norm())) / norm
        targets = gt[1:-1].clone()
        if posed:
            targets[:, :3, 3] /= norm
        else:
            targets[:, :3, 3] *= factor
        cams, k = cube_cameras(targets)
        k[:, :2] *= 256
        near, far = (0.1, 10.0) if case.dataset == "replica" else (0.45, 50.0)
        outputs = []
        for i in range(0, len(cams), 3):
            color, _, _ = self.head.gs_renderer.rasterizer.rasterize_batches(
                *params,
                cams[None, i : i + 3],
                k[None, i : i + 3],
                width=256,
                height=256,
                sh_degree=self.head.gs_renderer.sh_degree,
                near_plane=near * factor,
                far_plane=far * factor,
            )
            outputs.append(color[0].permute(0, 3, 1, 2))
        prediction = stitch(torch.cat(outputs)).permute(0, 2, 3, 1)
        np.save(case.output / "rgb.npy", prediction.float().cpu().numpy())
