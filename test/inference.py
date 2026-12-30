"""GenFusion360 paper inference. Run from this directory, e.g.

  python inference.py all --data /datasets --benchmarks /path/to/benchmarks
  python inference.py sparse --dataset replica --views 3 --scene scan1 --data /datasets
  python inference.py nvs --pose rgb --root replica_pano=/path/to/test --dataset replica

Use the paper benchmark bundle. Table 1 uses sparse/*.json and sparse/text/,
Table 2 uses memory/*.json, Table 3 uses geometry/*.json and panorama/*.json.
The separate trajectory task uses trajectory/{cases.json,inputs,renders,text}.
For a multi-GPU run start one process per GPU with --shard i/N. Score once
after all shards have finished, with the same task and dataset filters.
--data contains replica (G4Splat), scannetpp (WAI), replica_pano (test),
360loc, real_world (parent of real_world_data), habi (perspective scenes/),
habi127 (original HABI panoramas), and trajectory (held-out comparison/).
Override individual roots with --root. All paths except CLI overrides are
relative to the release. 'all' selects Tables 1, 2, 3a and 3b.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from genfusion360.generation.text import empty_prompt_path  # noqa: E402
from genfusion360.reconstruction.checkpoint import GLOBAL3DGS  # noqa: E402
from genfusion360.reconstruction.model import (  # noqa: E402
    Reconstructor,
    autocast,
    fit_cameras,
    load_geometry,
)
from genfusion360.scene import Scene, View  # noqa: E402

MAIN = {
    "sparse": {"replica": 8, "scannetpp": 50},
    "memory": {"habi": 10},
    "geometry": {"replica": 90, "360loc": 100, "real_world": 100},
    "nvs": {"replica": 68, "360loc": 500, "habi127": 127},
}
TASKS = {**MAIN, "trajectory": {"habi": 254}}
KEYS = ("means", "quats", "scales", "opacities", "sh")


@dataclass
class Case:
    task: str
    dataset: str
    setting: str
    name: str
    record: dict
    root: Path
    output: Path

    def signature(self):
        raw = json.dumps([self.task, self.dataset, self.setting, self.name, self.record], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def text_path(self, args):
        stem = f"{self.dataset}_{self.setting}_{self.name}" if self.task == "sparse" else self.name
        return args.benchmarks / self.task / "text" / f"{stem}.safetensors"

    def predictions(self):
        if self.task == "sparse":
            yield "depth.npz"
            for view in self.record["novel_views"]:
                yield f"pred/{view['id']}.jpg"
        elif self.task == "geometry":
            yield "geometry.npz"
        elif self.task == "nvs":
            yield "rgb.npy"
        elif self.task == "memory":
            for stage in ("before", "after"):
                for i in range(2):
                    yield f"{stage}/pano_{i:03}.png"
        else:
            for i in range(len(self.record["commands"])):
                yield f"pano_{i:03}.png"

    def checksums(self):
        # A truncated JPEG can still decode. Verify the exact bytes used for scoring.
        result = {}
        for name in self.predictions():
            with (self.output / name).open("rb") as f:
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
                result[name] = digest.hexdigest()
        return result

    def complete(self, run=None):
        try:
            saved = read_json(self.output / "complete.json")
            return (
                saved["signature"] == self.signature()
                and (run is None or saved["run"] == run)
                and saved["files"] == self.checksums()
            )
        except (OSError, KeyError, json.JSONDecodeError):
            return False


def check_inputs(args, selected):
    """Check inference dependencies without importing CUDA extensions or reading targets."""
    required = set()
    for case in selected:
        task, row = case.task, case.record
        if task != "trajectory":
            required.add(args.weights / GLOBAL3DGS)
        if task in ("sparse", "memory", "trajectory"):
            empty_file = "empty-sparse.safetensors" if task == "sparse" else "empty.safetensors"
            required.update(
                [
                    empty_prompt_path(args.weights, empty_file),
                    args.weights / "generator.safetensors",
                    args.wan / "Wan2.1_VAE.pth",
                ]
            )
            index = args.wan / "diffusion_pytorch_model.safetensors.index.json"
            if index not in required:
                required.add(index)
                if index.is_file():
                    required.update(args.wan / p for p in read_json(index)["weight_map"].values())
        if task in ("sparse", "trajectory"):
            required.add(case.text_path(args))
        if task == "trajectory":
            required.update([case.root / row["image"], case.root / row["render"]])
        elif task in ("memory", "sparse"):
            for stage in row.values() if task == "memory" else [row]:
                required.update(v.image for v in Scene.parse(stage, case.root).observations)
        else:
            images = row["images"]
            paths = images[: int(case.setting[:-1])] if task == "geometry" else [images[0], images[-1]]
            required.update(case.root / p for p in paths)
    missing = sorted(path for path in required if not path.is_file())
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing inference files, first 10: {missing[:10]}")
    print(f"Found {len(required)} input files for {len(selected)} cases.")
    for key, n in sorted(Counter((c.task, c.dataset, c.setting) for c in selected).items()):
        print(*key, n)


def arguments(description, scoring=False):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("task", choices=["all", *TASKS])
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=ROOT / "benchmarks",
        help="Frozen paper input manifests and conditions (default: benchmarks/)",
    )
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data", help="Root of the dataset directories listed above"
    )
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="KEY=DIR",
        help="Repeat to override dataset directories",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/test")
    parser.add_argument("--dataset", help="replica, scannetpp, 360loc, real_world, habi or habi127")
    parser.add_argument("--scene", help="One exact manifest key, for testing")
    parser.add_argument("--views", type=int, help="Table 1: 3/6/9. Table 3a: 2/4/8")
    parser.add_argument("--pose", choices=["gt", "rgb"], help="Table 3b only")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    if scoring:
        parser.add_argument(
            "--gt-rgb",
            type=Path,
            help="Optional Table 1 pre-resized references, <dataset>/<scene>/target/<id>.png",
        )
        parser.add_argument(
            "--gt-depth",
            type=Path,
            help="Optional Table 1 reference depth cache, <dataset>/<K>v/_gt/<scene>.npz",
        )
        parser.add_argument("--faed", type=Path, help="PanFusion FAED assets for trajectory")
    else:
        parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints")
        parser.add_argument("--wan", type=Path)
        parser.add_argument("--offload", type=int, default=28, help="Wan blocks on CPU, 0-40")
        parser.add_argument(
            "--check-inputs",
            action="store_true",
            help="Verify inference paths and print case counts without running a model",
        )
        parser.add_argument(
            "--resume",
            action="store_true",
            help="Reuse completed cases in this output with matching input paths. Use a fresh output when replacing weights in place",
        )
        parser.add_argument("--shard", default="0/1", help="Zero-based worker, e.g. 0/4 through 3/4")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(HERE):
        parser.error("Choose an output directory outside test/")
    if args.views is not None and args.views not in {"sparse": [3, 6, 9], "geometry": [2, 4, 8]}.get(
        args.task, []
    ):
        parser.error("--views requires sparse (3/6/9) or geometry (2/4/8)")
    if args.pose and args.task != "nvs":
        parser.error("--pose requires nvs")
    if args.task == "all" and (args.dataset or args.scene):
        parser.error("Choose a specific task when filtering cases")
    args.roots = {}
    for spec in args.root:
        key, sep, path = spec.partition("=")
        if (
            not sep
            or not path
            or key
            not in (
                "replica",
                "scannetpp",
                "replica_pano",
                "360loc",
                "real_world",
                "habi",
                "habi127",
                "trajectory",
            )
        ):
            parser.error(f"Invalid --root {spec}")
        args.roots[key] = Path(path)
    if not scoring:
        args.wan = args.wan or args.weights / "Wan2.1-I2V-14B-480P"
        if not 0 <= args.offload <= 40:
            parser.error("Expected --offload between 0 and 40")
    return args


def data_root(args, key):
    return args.roots.get(key, args.data / key)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cases(args):
    for task in MAIN if args.task == "all" else [args.task]:
        for ds, count in TASKS[task].items():
            if args.dataset and ds != args.dataset:
                continue
            root = data_root(args, "replica_pano" if ds == "replica" and task != "sparse" else ds)
            base = args.benchmarks
            if task == "sparse":
                manifests = {
                    f"{k}v": base / f"sparse/{ds}_{k}v.json" for k in [3, 6, 9] if args.views in (None, k)
                }
            elif task == "geometry":
                manifests = {"geometry": base / f"geometry/{ds}.json"}
            elif task == "nvs":
                manifests = {"nvs": base / f"panorama/{ds}.json"}
            elif task == "memory":
                manifests = {"joint": base / "memory/initial.json"}
                updates = read_json(base / "memory/update.json")
            else:
                manifests = {"clip": base / "trajectory/cases.json"}
                root = base / "trajectory"
            for key, path in manifests.items():
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing {path}. Supply the frozen paper split using --benchmarks DIR."
                    )
                records = read_json(path)
                if len(records) != count:
                    raise ValueError(f"{path}: expected {count} paper cases, got {len(records)}")
                for name, row in records.items():
                    if args.scene and name != args.scene:
                        continue
                    settings = [key]
                    if task == "geometry":
                        settings = [f"{k}v" for k in row["sizes"] if args.views in (None, k)]
                    elif task == "nvs":
                        settings = [args.pose] if args.pose else ["gt", "rgb"]
                    elif task == "memory":
                        row = {"initial": row, "update": updates[name]}
                    for setting in settings:
                        yield Case(
                            task, ds, setting, name, row, root, args.output / task / ds / setting / name
                        )


def photos(path, resize=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if resize:
            im = im.resize(resize, Image.Resampling.LANCZOS)
        return np.array(im)


def sparse_cameras(case):
    """Order matters for alignment. Novel cameras precede the observed ones."""
    row = case.record
    w, h = row["eval_wh"]
    views = row["novel_views"]
    intr = [v["K"] for v in views]
    for view in row["observations"]:
        with Image.open(case.root / view["image"]) as im:
            intr.append(np.diag([w / im.width, h / im.height, 1]) @ view["K"])
    return np.array([v["c2w"] for v in views + row["observations"]], np.float64), np.array(intr, np.float64)


def geometry(case, net, device):
    from panorama_inference import argus_grid_coords, dvlt_images, sample_wrapped

    n = int(case.setting[:-1])
    images = [photos(case.root / p) for p in case.record["images"][:n]]
    frames = dvlt_images(images, case.record["roll_560"][:n]).to(device)
    models = torch.full((1, n), 2, device=device, dtype=torch.long)
    with autocast(device):
        out = net.forward_inference(frames, models)
    rays = out["rays"].float()
    poses, _ = fit_cameras(rays, models)
    x, y = argus_grid_coords(device)
    sampled = sample_wrapped(rays[0].double(), x, y, "bilinear")
    depth = sample_wrapped(out["depth"][0].double(), x, y, "nearest")[..., 0]
    points = sampled[..., 3:6] + F.normalize(sampled[..., :3], dim=-1) * depth[..., None]
    np.savez(
        case.output / "geometry.npz",
        c2w=poses[0].cpu().numpy(),
        range=depth.cpu().numpy(),
        points=points.cpu().numpy(),
    )


def render_sparse(case, net, views):
    """Render normalized Gaussians directly. Do not filter or export through PLY."""
    from genfusion360.reconstruction.inputs import reconstruction_inputs

    inputs = reconstruction_inputs(views, net.device, 504, sparse=True)
    splats, scale = net(*inputs, normalized=True)
    params = [splats[k][None].float() for k in KEYS]
    world, intr = sparse_cameras(case)
    local = np.linalg.inv(inputs[1][0].double().cpu().numpy()) @ world
    local[:, :3, 3] /= float(scale)
    poses = torch.as_tensor(local, dtype=torch.float32, device=net.device)
    ks = torch.as_tensor(intr, dtype=torch.float32, device=net.device)
    w, h = case.record["eval_wh"]
    targets = case.record["novel_views"]
    pred = case.output / "pred"
    pred.mkdir(exist_ok=True)
    depths = []
    for i in range(len(world)):
        rgb, z, alpha = net.head.gs_renderer.rasterizer.rasterize_batches(
            *params, poses[None, i : i + 1], ks[None, i : i + 1], w, h, sh_degree=1
        )
        if i < len(targets):
            im = (rgb[0, 0].float().clamp(0, 1) * 255).round().byte().cpu().numpy()
            path = pred / (targets[i]["id"] + ".jpg")
            if not cv2.imwrite(str(path), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise OSError(path)
        depth = (z[0, 0, :, :, 0].float() * scale).masked_fill(~(alpha[0, 0, :, :, 0] > 0.5), float("nan"))
        depths.append(depth[::4, ::4].cpu().numpy())
    np.savez(case.output / "depth.npz", depth=np.stack(depths))


def trajectory_sample(case):
    from genfusion360.generation.views import pack_views

    row = case.record
    source = View(case.root / row["image"], np.asarray(row["c2w"]), None, True)
    goals = [View(None, source.pose @ p, None, True) for p in row["commands"]]
    sample = pack_views([source], goals, trajectory=True, caption=row["caption"])
    with np.load(case.root / row["render"]) as archive:
        np.testing.assert_allclose(archive["c2w"], sample["c2w"], atol=3e-6)
        np.testing.assert_array_equal(archive["is_source"], sample["is_source"])
        sample.update(render_rgb=archive["render_rgb"], render_conf=archive["render_conf"], render_ok=True)
    return sample, goals


class Generation:
    def __init__(self, args, task, device):
        from genfusion360.generation.condition import load_wan_vae
        from genfusion360.generation.model import build_mvwan

        self.args = args
        self.device = device
        self.recon = None if task == "trajectory" else Reconstructor(args.weights, device, mode=task)
        self.final = Reconstructor(args.weights, device, mode="sparse_final") if task == "sparse" else None
        self.net = build_mvwan(args.wan, args.weights / "generator.safetensors")
        self.net.eval().requires_grad_(False).place(device, args.offload)
        for block in self.net.dit.blocks:
            block.ffn_chunk = {"sparse": 0, "memory": 1024, "trajectory": 4096}[task]
        self.vae = load_wan_vae(args.wan / "Wan2.1_VAE.pth", device)

    def generate(self, case, sample, targets, folder):
        from safetensors.torch import load_file

        from genfusion360.generation.condition import Conditioner
        from genfusion360.generation.sample import sample_targets
        from genfusion360.generation.text import PerViewText

        captions = {}
        if sample.get("caption"):
            ctx = load_file(case.text_path(self.args))["context"]
            captions[sample["caption"]] = ctx[0]
        empty_file = "empty-sparse.safetensors" if case.task == "sparse" else "empty.safetensors"
        text = PerViewText(self.args.weights, self.device, captions, empty_file=empty_file)
        cond = Conditioner(self.vae, text, self.device)
        result = sample_targets(self.net, cond, sample, steps=50, shift=5.0, seed=0, cfg_scale=2.0)
        folder.mkdir(exist_ok=True)
        views = []
        for i, (im, goal) in enumerate(zip(result, targets, strict=True)):
            path = folder / f"pano_{i:03}.png"
            Image.fromarray(im).save(path)
            views.append(View(path, goal.pose, None, True))
        return views

    def __call__(self, case):
        from genfusion360.generation.views import pack_views
        from genfusion360.reconstruction.inputs import reconstruction_inputs
        from genfusion360.reconstruction.render import render_condition
        from genfusion360.reconstruction.visibility import memory_condition

        if case.task == "trajectory":
            sample, goals = trajectory_sample(case)
            self.generate(case, sample, goals, case.output)
        elif case.task == "sparse":
            scene = Scene.parse(case.record, case.root)
            sample = pack_views(scene.observations, scene.targets, height=480, caption=scene.caption)
            render_condition(self.recon, sample, side=504)
            views = self.generate(case, sample, scene.targets, case.output)
            render_sparse(case, self.final, views)
        else:
            memory = []
            for stage, folder in (("initial", "before"), ("update", "after")):
                row = case.record[stage]
                scene = Scene.parse(row, case.root)
                photos = scene.observations
                if memory:
                    np.testing.assert_allclose([v.pose for v in memory], row["memory"], atol=1e-5)
                    np.testing.assert_allclose(row["memory"], row["targets"][: len(memory)], atol=1e-5)
                sources = [photos[i] for i in row.get("source_indices", range(len(photos)))] + memory
                sample = pack_views(sources, scene.targets, height=480, caption="")
                inputs = reconstruction_inputs(photos, self.device, 504)
                memory_condition(self.recon(*inputs), inputs, scene.targets, sample)
                memory = self.generate(case, sample, scene.targets, case.output / folder)


def build(args, task, device):
    if task in ("sparse", "memory", "trajectory"):
        return Generation(args, task, device)
    net = load_geometry(args.weights / GLOBAL3DGS, device, conditioned=False, decode_chunk_size=128)
    if task == "geometry":
        return lambda case: geometry(case, net, device)
    from panorama_inference import PanoramaNVS

    return PanoramaNVS(net, args.weights, device)


@torch.inference_mode()
def main():
    args = arguments(__doc__)
    device = torch.device(args.device)
    index, total = map(int, args.shard.split("/"))
    if not 0 <= index < total:
        raise ValueError("Expected 0 <= worker < shard count")
    selected = list(cases(args))[index::total]
    if not selected:
        raise ValueError("No matching benchmark cases. Check dataset, scene and shard.")
    if args.check_inputs:
        check_inputs(args, selected)
        return
    if device.type != "cuda" and any(c.task != "geometry" for c in selected):
        raise RuntimeError(
            "Generation and Gaussian rasterization require CUDA. Only geometry inference can run on CPU."
        )
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    model = task = None
    for i, case in enumerate(selected, 1):
        done = case.output / "complete.json"
        run = {
            "weights": str(args.weights.resolve()),
            "wan": str(args.wan.resolve()),
            "data": str(case.root.resolve()),
            "benchmarks": str(args.benchmarks.resolve()),
        }
        if args.resume and case.complete(run):
            continue
        print(f"[{i}/{len(selected)}] {case.task} {case.dataset} {case.setting} {case.name}", flush=True)
        if case.task != task:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            task = case.task
            torch.backends.cuda.matmul.allow_tf32 = task in ("sparse", "memory")
            torch.backends.cudnn.allow_tf32 = task != "trajectory"
            model = build(args, task, device)
        torch.manual_seed(0)
        np.random.seed(0)
        case.output.mkdir(parents=True, exist_ok=True)
        done.unlink(missing_ok=True)
        model(case)
        info = dict(signature=case.signature(), run=run, files=case.checksums())
        temp = done.with_suffix(".tmp")
        temp.write_text(json.dumps(info, indent=2))
        temp.replace(done)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
