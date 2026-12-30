"""Score GenFusion360 predictions against ground truth, with the same selectors as inference.py.

  python metrics.py all --data /datasets --benchmarks /path/to/benchmarks
  python metrics.py sparse --dataset replica --views 3 --scene scan1 --data /datasets

Extra dependencies beyond requirements.txt:
  python -m pip install scipy scikit-image open3d trimesh
LPIPS needs the torchvision VGG16 weights. Scoring expects all selected
predictions. Results are stored beside the predictions under --output.
Table 1 uses the raw Replica mesh and WAI EXRs unless --gt-depth is given.
Use --gt-rgb to supply pre-resized Table 1 targets.
"""

import os
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.dont_write_bytecode = True
from inference import (  # noqa: E402
    arguments,
    cases,
    data_root,
    photos,
    read_json,
    sparse_cameras,
)


def average(rows):
    if not rows or any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError("Missing or inconsistent scores")
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def image(path, wh=None, depth=False):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_COLOR)
    if a is None:
        raise OSError(path)
    if wh:
        a = cv2.resize(a, tuple(wh), interpolation=cv2.INTER_NEAREST if depth else cv2.INTER_AREA)
    return a if depth else a[:, :, ::-1].copy()


@lru_cache(maxsize=2)
def perceptual(device, spatial):
    import lpips

    return lpips.LPIPS(net="vgg", spatial=spatial, verbose=False).eval().to(device)


def gaussian_ssim(a, b):
    x = torch.arange(-5, 6, device=a.device, dtype=a.dtype)
    k = torch.exp(-x.square() / 4.5)
    k = k / k.sum()
    win = torch.outer(k, k).expand(3, 1, 11, 11).contiguous()

    def blur(t):
        return F.conv2d(t, win, groups=3)

    ma, mb = blur(a), blur(b)
    cov = blur(a * b) - ma * mb
    var = blur(a * a) - ma.square() + blur(b * b) - mb.square()
    return float(
        (
            ((2 * ma * mb + 0.01**2) * (2 * cov + 0.03**2))
            / ((ma.square() + mb.square() + 0.01**2) * (var + 0.03**2))
        ).mean()
    )


def rgb_score(pred, gt, task, device):
    from skimage.metrics import structural_similarity

    if pred.shape != gt.shape:
        raise ValueError(f"RGB shapes differ: {pred.shape}, {gt.shape}")

    def unit(x):
        return x.astype(np.float64) / 255 if x.dtype == np.uint8 else x

    pred, gt = unit(pred), unit(gt)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite RGB prediction")
    a, b = torch.from_numpy(np.stack([pred, gt])).to(device, dtype=torch.float32).permute(0, 3, 1, 2).split(1)
    sparse = task == "sparse"
    lp = float(perceptual(device, sparse)(a, b, normalize=True).mean())
    err = (pred - gt) ** 2
    if sparse:
        mse = max(err.mean(), 1e-10)
    else:
        row_weights = np.sin(np.pi * (np.arange(len(gt)) + 0.5) / len(gt))
        mse = np.average(err.mean(axis=(1, 2)), weights=row_weights)
    if task == "memory":
        ssim = gaussian_ssim(a, b)
    else:
        score = structural_similarity(
            pred, gt, channel_axis=-1, data_range=1.0, win_size=11, gaussian_weights=True, full=sparse
        )
        # The Table 1 implementation averages the SSIM map including borders.
        ssim = float(score[1].mean() if sparse else score)
    return {
        "PSNR" if sparse else "WS-PSNR": float(-10 * np.log10(max(mse, 1e-12))),
        "SSIM": ssim,
        "LPIPS": lp,
    }


def cloud(x):
    import open3d as o3d

    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.ascontiguousarray(x, dtype=np.float64)))


def icp(source, target):
    from open3d.pipelines import registration

    return registration.registration_icp(
        source, target, 0.1, np.eye(4), registration.TransformationEstimationPointToPoint()
    ).transformation


def transform(x, matrix):
    return x @ matrix[:3, :3].T + matrix[:3, 3]


def reference_depth(args, case, frames, origins, directions):
    if args.gt_depth:
        path = args.gt_depth / case.dataset / case.setting / "_gt" / (case.name + ".npz")
        with np.load(path) as cache:
            return cache["depth"]
    root = case.root / case.name
    if case.dataset == "scannetpp":
        ids = [v["id"] for v in case.record["novel_views"]] + [
            Path(v["image"]).stem for v in case.record["observations"]
        ]
        z = np.stack(
            [image(root / frames[i]["rendered_depth"], case.record["eval_wh"], True)[::4, ::4] for i in ids]
        )
        return np.where(z > 0, z, np.nan)
    import open3d as o3d
    import trimesh

    mesh = trimesh.load(str(root / "gt_mesh/scene_mesh.ply"), process=False, force="mesh")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)),
    )
    rays = np.concatenate([origins, directions], axis=-1).astype(np.float32)
    z = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return np.where(np.isfinite(z), z, np.nan)


def sparse_geometry(args, case, frames):
    from scipy.spatial import cKDTree

    poses, ks = sparse_cameras(case)
    w, h = case.record["eval_wh"]
    y, x = np.mgrid[:h:4, :w:4] + 0.5
    dirs = np.stack(
        [
            np.stack([(x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1], np.ones_like(x)], -1) @ p[:3, :3].T
            for p, k in zip(poses, ks)
        ]
    )
    origins = np.broadcast_to(poses[:, None, None, :3, 3], dirs.shape)
    ref = reference_depth(args, case, frames, origins, dirs)
    with np.load(case.output / "depth.npz") as archive:
        z = archive["depth"]
    if z.shape != ref.shape or z.shape != dirs.shape[:-1]:
        raise ValueError(f"Invalid depth shapes {z.shape}, {ref.shape}, {dirs.shape}")

    def points(depth):
        ok = np.isfinite(depth) & (depth > 1e-4)
        if not ok.any():
            raise ValueError("Empty point set")
        return origins[ok] + depth[ok, None] * dirs[ok]

    gt = points(ref)
    # Unknown GT regions are excluded only in the precision direction.
    visible = points(np.where(np.isfinite(ref), z, np.nan))
    inv = np.linalg.inv(poses[0])

    def center_scale(x):
        p = torch.from_numpy(transform(x, inv))
        shift = p[:, 2].median()
        p[:, 2] -= shift
        return shift, (p - p.median(dim=0).values).norm(dim=-1).median()

    pz, ps = center_scale(visible)
    gz, gs = center_scale(gt)
    scale = float(gs / ps.clamp(0.001, 1000))
    local = np.eye(4)
    local[:3, :3] *= scale
    local[2, 3] = float(gz - scale * pz)
    initial = poses[0] @ local @ inv
    final = icp(cloud(transform(visible, initial)), cloud(gt)) @ initial

    def voxel(x):
        return np.asarray(cloud(x).voxel_down_sample(0.02).points)

    target = voxel(gt)
    precision = (cKDTree(target).query(voxel(transform(visible, final)))[0] < 0.05).mean()
    recall = (cKDTree(voxel(transform(points(z), final))).query(target)[0] < 0.05).mean()
    return dict(
        precision=100 * precision,
        recall=100 * recall,
        Fscore=200 * precision * recall / max(precision + recall, 1e-12),
    )


def sparse(args, case):
    root = case.root / case.name
    frames = {}
    if case.dataset == "scannetpp" and not (args.gt_rgb and args.gt_depth):
        frames = {f["frame_name"]: f for f in read_json(root / "scene_meta.json")["frames"]}
    scores = sparse_geometry(args, case, frames)
    rows = []
    for view in case.record["novel_views"]:
        idx = view["id"]
        path = frames[idx]["image"] if frames else f"images/{idx}_rgb.png"
        gt = (
            image(args.gt_rgb / case.dataset / case.name / "target" / (idx + ".png"))
            if args.gt_rgb
            else image(root / path, case.record["eval_wh"])
        )
        rows.append(rgb_score(image(case.output / f"pred/{idx}.jpg"), gt, case.task, args.device))
    return {**scores, **average(rows)}


# Original HABI frame identifiers for the two fixed old locations in Table 2.
OLD = {
    "scene063": (59, 17),
    "scene052": (40, 47),
    "scene120": (48, 153),
    "scene118": (16, 4),
    "scene028": (34, 15),
    "scene032": (12, 1),
    "scene067": (151, 67),
    "scene073": (48, 15),
    "scene018": (3, 46),
    "scene093": (49, 79),
}


def memory(args, case):
    scene = case.record["initial"]["observations"][0]["image"].split("/")[1]
    root = data_root(args, "habi127") / scene / "rgb"
    gt = [image(root / f"{fid:06}.png", (960, 480)) for fid in OLD[case.name]]
    results = {}
    for key in ("before", "after"):
        results[key] = average(
            [
                rgb_score(image(case.output / key / f"pano_{i:03}.png"), target, "memory", args.device)
                for i, target in enumerate(gt)
            ]
        )
    results["change"] = {k: v - results["before"][k] for k, v in results["after"].items()}
    return results


def geometry_gt(case):
    poses, depths = [], []
    n = int(case.setting[:-1])
    for path, shift in zip(case.record["images"][:n], case.record["roll_560"][:n], strict=True):
        path = case.root / path
        scene = path.parent.parent
        if case.dataset == "replica":
            pose = np.eye(4, dtype=np.float32)
            i = int(path.stem)
            pose[:3, :3] = np.load(scene / "rotation.npy")[i] @ np.diag([-1, -1, 1])
            pose[:3, 3] = np.load(scene / "translation.npy")[i].reshape(3)
            z = image(scene / "pano_depth" / path.name, depth=True).astype(np.float32) / 1000
        elif case.dataset == "360loc":
            pose = np.asarray(read_json(scene / "camera_pose.json")[path.name], np.float32)
            z = image(scene / "depth" / (path.stem + ".png"), depth=True).astype(np.float32) / 100
        else:
            pose = np.loadtxt(path.parent / "extrinsics.txt", dtype=np.float32)
            z = image(path.parent / "depth_image.png", depth=True).astype(np.float32) / np.loadtxt(
                path.parent / "depth_scale.txt", dtype=np.float32
            )
        z = cv2.resize(z, (560, 280), interpolation=cv2.INTER_NEAREST)
        depths.append(np.roll(z, shift, axis=1)[42:238])
        theta = shift * 2 * np.pi / 560
        c, s = np.cos(theta), np.sin(theta)
        pose[:3, :3] = pose[:3, :3] @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        poses.append(pose)
    gt = torch.tensor(np.stack(poses))
    ref = torch.eye(4)
    ref[:3, :3] = gt[0, :3, :3].T
    ref[:3, 3] = -ref[:3, :3] @ gt[0, :3, 3]
    gt = ref @ gt
    y, x = np.mgrid[42:238, :560]
    lon, lat = 2 * np.pi * (x / 560 - 0.5), np.pi * (y / 280 - 0.5)
    directions = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    depth = np.stack(depths)
    camera = torch.tensor(directions * depth[..., None], dtype=torch.float32)
    points = torch.einsum("nij,nhwj->nhwi", gt[:, :3, :3], camera) + gt[:, None, None, :3, 3]
    return gt, torch.from_numpy(depth), points.numpy()


def pose_auc(pred, gt):
    from genfusion360.reconstruction.dvlt.rotation import mat_to_quat

    i, j = torch.triu_indices(len(gt), len(gt), offset=1)
    a, b = [torch.linalg.inv(p[i]) @ p[j] for p in (pred, gt)]
    qa, qb = [mat_to_quat(p[:, :3, :3]) for p in (a, b)]
    dot = (qa * qb).sum(-1)
    r = torch.acos((1 - 2 * (1 - dot.square()).clamp_min(1e-15)).clamp(-1, 1))
    t = torch.acos(F.cosine_similarity(a[:, :3, 3], b[:, :3, 3]).abs().clamp_max(1))
    errors = torch.rad2deg(torch.maximum(r, t))
    return float(torch.histc(errors, bins=5, min=0, max=5).cumsum(0).mean() * 100 / len(errors))


def abs_rel(pred, gt):
    errors = []
    for p, g in zip(pred, gt, strict=True):
        valid = (g > 0) & (g < 100)
        if valid.any():
            p, g = p[valid], g[valid]
            s = (p * g).sum() / p.square().sum()
            for _ in range(10):
                w = 1 / ((s * p - g).abs() + 1e-8)
                s = (w * p * g).sum() / (w * p.square()).sum()
            errors.append((s.clamp_min(0.001) * p - g).abs() / g)
    return float(torch.cat(errors).mean())


def point_metrics(pred, gt):
    from scipy.spatial import cKDTree

    # Corresponding valid pixels give the initial Umeyama similarity.
    x, y = pred.T, gt.T
    mx, my = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    a, b = x - mx, y - my
    u, d, v = np.linalg.svd(b @ a.T / len(pred))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(v) < 0:
        sign[-1, -1] = -1
    rot = u @ sign @ v
    scale = np.trace(np.diag(d) @ sign) / np.square(a).sum(0).mean()
    aligned = scale * np.einsum("nj,ij->ni", pred, rot) + (my - scale * rot @ mx).T
    source, target = cloud(aligned), cloud(gt)
    source.transform(icp(source, target))
    source.estimate_normals()
    target.estimate_normals()

    def compare(p, q):
        distances, idx = cKDTree(np.asarray(q.points)).query(np.asarray(p.points))
        nc = np.abs((np.asarray(p.normals) * np.asarray(q.normals)[idx]).sum(-1))
        return float(distances.mean()), float(nc.mean())

    acc, n1 = compare(source, target)
    comp, n2 = compare(target, source)
    return dict(Acc=acc, Comp=comp, NC=(n1 + n2) / 2)


def geometry(case):
    gt, depth, world = geometry_gt(case)
    mask = depth.numpy() > 1e-8
    with np.load(case.output / "geometry.npz") as archive:
        poses = torch.from_numpy(archive["c2w"]).float()
        z = torch.from_numpy(archive["range"]).float()
        xyz = archive["points"].astype(np.float32)
    if poses.shape != gt.shape or depth.shape != z.shape or world.shape != xyz.shape:
        raise ValueError("Geometry prediction does not match the Argus grid")
    return dict(AUC5=pose_auc(poses, gt), AbsRel=abs_rel(z, depth), **point_metrics(xyz[mask], world[mask]))


def nvs(args, case):
    pred = np.load(case.output / "rgb.npy")
    targets = case.record["images"][1:-1]
    return average(
        [
            rgb_score(
                frame, photos(case.root / path, (1024, 512)).astype(np.float32) / 255.0, "nvs", args.device
            )
            for frame, path in zip(pred, targets, strict=True)
        ]
    )


def rotate_panorama(im, rotation):
    """Known HABI camera rotation, with longitude wrap and latitude clamp."""
    h, w = im.shape[:2]
    lon = 2 * np.pi * ((np.arange(w) + 0.5) / w - 0.5)
    lat = np.pi * (0.5 - (np.arange(h) + 0.5) / h)
    rays = np.stack(
        np.broadcast_arrays(
            np.cos(lat)[:, None] * np.sin(lon)[None],
            -np.sin(lat)[:, None] * np.ones((1, w)),
            np.cos(lat)[:, None] * np.cos(lon)[None],
        ),
        axis=-1,
    )
    rays = rays @ rotation.T
    x = (np.arctan2(rays[:, :, 0], rays[:, :, 2]) / (2 * np.pi) + 0.5) * w - 0.5
    y = (0.5 - np.arcsin(np.clip(-rays[:, :, 1], -1, 1)) / np.pi) * h - 0.5
    padded = np.concatenate([im[:, -1:], im, im[:, :1]], axis=1)
    return cv2.remap(
        padded,
        (np.mod(x + 0.5, w) + 0.5).astype("float32"),
        np.clip(y, 0, h - 1).astype("float32"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


class FAED:
    """PanFusion RGB encoder. Compute the Fréchet distance over the whole cohort."""

    def __init__(self, assets, device):
        import importlib.util

        spec = importlib.util.spec_from_file_location("panfusion", assets / "modules.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        net = module.AutoEncoder()
        state = torch.load(assets / "faed.ckpt", map_location="cpu", weights_only=True)["state_dict"]
        net.load_state_dict({k.removeprefix("net."): v for k, v in state.items()})
        self.encoder = net.encoder.eval().to(device)
        self.device = device
        self.rows = []

    def add(self, pred, gt):
        pair = torch.from_numpy(np.stack([pred, gt])).permute(0, 3, 1, 2).to(self.device)
        features = self.encoder(pair.float() / 127.5 - 1).mean(dim=3)
        weights = torch.cos(
            torch.linspace(torch.pi / 2, -torch.pi / 2, features.shape[-1], device=self.device)
        )
        self.rows.append((features * weights).flatten(1).cpu().double())

    def score(self):
        a, b = torch.stack(self.rows).unbind(1)
        delta = (a.mean(0) - b.mean(0)).square().sum()
        x, y = [z - z.mean(0) for z in (a, b)]
        cross = torch.linalg.svdvals(x @ y.T).sum()
        return float(delta + (x.square().sum() + y.square().sum() - 2 * cross) / (len(a) - 1))


def trajectory(args, case, rotations, faed):
    scene, clip = case.name.split("_", 1)
    root = data_root(args, "trajectory") / "comparison" / scene / clip / "views"
    rows = []
    for i, rot in enumerate(rotations[case.name]):
        pred = rotate_panorama(photos(case.output / f"pano_{i:03}.png"), np.array(rot))
        gt = photos(root / f"{16 * (i + 1):03}/gt.png")
        rows.append(rgb_score(pred, gt, "trajectory", args.device))
        faed.add(pred, gt)
    return average(rows)


@torch.inference_mode()
def main():
    args = arguments(__doc__, scoring=True)
    selected = list(cases(args))
    if not selected:
        raise ValueError("No matching benchmark cases")
    for case in selected:
        if not case.complete():
            raise ValueError(
                f"Missing, damaged or incompatible predictions in {case.output}. Run inference.py with the same selection."
            )
    if args.task == "trajectory":
        if not args.faed:
            raise ValueError(
                "--faed must point to a trusted PanFusion directory with modules.py and faed.ckpt"
            )
        faed = FAED(args.faed, args.device)
        rotations = read_json(args.benchmarks / "trajectory/scoring_rotations.json")
    groups = defaultdict(list)
    for i, case in enumerate(selected, 1):
        if case.task == "sparse":
            results = {case.setting: sparse(args, case)}
        elif case.task == "memory":
            results = memory(args, case)
        elif case.task == "geometry":
            results = {case.setting: geometry(case)}
        elif case.task == "nvs":
            results = {case.setting: nvs(args, case)}
        else:
            results = {case.setting: trajectory(args, case, rotations, faed)}
        (case.output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        print(
            f"[{i}/{len(selected)}] {case.task}/{case.dataset}/{case.name}", json.dumps(results), flush=True
        )
        for setting, row in results.items():
            groups[f"{case.task}/{case.dataset}/{setting}"].append(row)
            if case.task in ("geometry", "nvs") and not args.dataset and not args.scene:
                groups[f"{case.task}/pooled/{setting}"].append(row)
    summary = {key: dict(samples=len(rows), **average(rows)) for key, rows in groups.items()}
    if args.task == "trajectory":
        summary["trajectory/habi/clip"]["FAED"] = faed.score()
    label = "_".join(str(x) for x in (args.task, args.dataset, args.views, args.pose, args.scene) if x)
    path = args.output / f"metrics_{label}.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(path, path.read_text())


if __name__ == "__main__":
    main()
