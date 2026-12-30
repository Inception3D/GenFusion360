"""Reconstruct, prepare conditions, generate, and rebuild the panoramic memory."""

import json
from dataclasses import replace

import numpy as np
import torch
from PIL import Image

from .generation.views import pack_views, save_condition
from .reconstruction.export import write_gaussians_ply
from .reconstruction.inputs import calibrated_views, reconstruction_inputs
from .reconstruction.model import Reconstructor
from .reconstruction.render import render_condition
from .reconstruction.visibility import memory_condition
from .scene import Scene, View, default_targets


def reconstructor(args, final=False):
    mode = "sparse_final" if final and args.mode == "sparse" else args.mode
    if mode == "trajectory":
        mode = "sparse_final" if final else "training"
    return Reconstructor(
        args.weights,
        args.device,
        mode=mode,
        anchors=args.anchors,
        geometry=args.geometry or args.global3dgs,
        gaussians=args.gaussians or args.global3dgs,
    )


@torch.inference_mode()
def reconstruct(args, scene):
    model = reconstructor(args, final=True)
    inputs = calibrated_views(model, scene.observations, args.side)
    splats = model(*reconstruction_inputs(inputs, model.device, args.side, sparse=args.mode == "sparse"))
    out = args.output / "scene.ply"
    count = write_gaussians_ply(
        out, *(splats[k].cpu().numpy() for k in ("means", "scales", "quats", "opacities", "sh"))
    )
    if not count:
        raise ValueError("The model produced no visible Gaussians")
    Scene(inputs, []).save(args.output / "reconstruction.json")
    print(f"Wrote {count:,} Gaussians to {out}")


def reanchor(panorama, before, after):
    """Attach each panorama to its nearest historical photo when estimating cameras again."""
    idx = min(range(len(before)), key=lambda i: np.linalg.norm(before[i].pose[:3, 3] - panorama.pose[:3, 3]))
    relative = np.linalg.inv(before[idx].pose) @ panorama.pose
    return replace(panorama, pose=after[idx].pose @ relative)


def update_views(model, scene, history, selected, side):
    """Keep synthetic appearance separate from the real views used for geometry."""
    previous, incoming = history.observations, scene.observations
    if not previous or not history.targets or any(v.image is None for v in history.targets):
        raise ValueError("Expected a completed memory.json with both photos and generated panoramas")
    photos = previous + incoming
    unposed = [v.pose is None for v in incoming]
    if any(unposed) and not all(unposed):
        raise ValueError("Provide cameras for all new photographs or omit them all")
    if any(unposed):
        photos = [replace(v, pose=None, k=None) for v in photos]
    calibrated = calibrated_views(model, photos, side)
    memory = history.targets
    if any(unposed):
        memory = [reanchor(v, previous, calibrated) for v in memory]
    indices = list(range(len(memory))) if selected is None else sorted(selected)
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(memory) for i in indices):
        raise ValueError("Memory indices must be distinct and in range")
    # Pure expansion can use the full memory as context even when only a
    # subset of the cameras is being revised.
    sources = calibrated[len(previous) :] + [memory[i] for i in indices] if incoming else memory
    targets = [replace(memory[i], image=None) for i in indices]
    for new in scene.targets:
        if not any(np.allclose(v.pose, new.pose, atol=1e-5, rtol=0) for v in targets):
            targets.append(new)
    keep = {i: v for i, v in enumerate(memory) if i not in indices}
    return calibrated, sources, targets, keep


@torch.inference_mode()
def prepare(args):
    scene = Scene.load(args.input, erp=args.erp)
    model = reconstructor(args)
    keep = {}
    if args.memory is not None:
        history = Scene.load(args.memory / "memory.json")
        photos, sources, targets, keep = update_views(model, scene, history, args.select, args.side)
    else:
        photos = sources = calibrated_views(model, scene.observations, args.side)
        targets = scene.targets or default_targets(photos, args.views)
    if args.mode == "memory" and (any(v.erp for v in photos) or not all(v.erp for v in targets)):
        raise ValueError(
            "Memory expects photographs and panoramic targets. Use --mode sparse for other projections."
        )
    if args.mode == "trajectory" and (
        not scene.targets or len(sources) != 1 or not sources[0].erp or not all(v.erp for v in targets)
    ):
        raise ValueError("Trajectory generation needs one panorama and panoramic targets")
    caption = scene.caption if args.prompt is None else args.prompt
    sample = pack_views(
        sources, targets, height=args.height, caption=caption, trajectory=args.mode == "trajectory"
    )
    if args.mode == "memory":
        inputs = reconstruction_inputs(photos, model.device, args.side)
        splats = model(*inputs)
        memory_condition(splats, inputs, targets, sample)
    else:
        render_condition(model, sample, side=args.side)
    sample["mode"] = args.mode
    save_condition(args.output / "condition.npz", sample)
    for j, frame in enumerate(sample["render_rgb"][~sample["is_source"]]):
        Image.fromarray(frame).save(args.output / f"render_{j:03}.png")
    Scene(photos, targets, caption).save(args.output / "cameras.json", retained=keep)
    print(f"Prepared {len(sources)} sources and {len(targets)} targets in {args.output}")
    return sample, Scene(photos, targets, caption), keep


@torch.inference_mode()
def generate(args, sample):
    from .generation.condition import Conditioner, load_wan_vae
    from .generation.model import build_mvwan, load_5b
    from .generation.sample import sample_targets
    from .generation.text import PerViewText, encode_captions

    device = torch.device(args.device)
    if args.prompt is not None:
        sample["caption"] = args.prompt
    small = getattr(args, "model", "14b") == "5b"
    if small and any(size % 32 for size in sample["frames"].shape[1:3]):
        raise ValueError("5B requires dimensions divisible by 32. Run prepare with --height 480.")
    captions = encode_captions([sample.get("caption")], args.wan, device, args.tokenizer)
    text = PerViewText(args.weights, device, captions, image_tokens=0 if small else 257)
    if small:
        version = "2.2"
        print("Loading the GenFusion360 5B generator", flush=True)
        net = load_5b(args.weights / "generator-5b.safetensors")
    else:
        version = "2.1"
        adapter = args.adapter or args.weights / "generator.safetensors"
        print(f"Loading Wan2.1 and {adapter}", flush=True)
        net = build_mvwan(args.wan, adapter)
    net.eval().requires_grad_(False).place(device, args.offload)
    for block in net.dit.blocks:
        block.ffn_chunk = {"memory": 1024, "trajectory": 4096, "sparse": 0}[args.mode]
    vae = load_wan_vae(args.wan / f"Wan{version}_VAE.pth", device, version=version)
    cond = Conditioner(vae, text, device)

    def progress(i, total, sigma):
        if i == 1 or i % 5 == 0 or i == total:
            print(f"Denoising {i}/{total}", flush=True)

    images = sample_targets(
        net, cond, sample, steps=args.steps, seed=args.seed, cfg_scale=args.cfg, progress_callback=progress
    )
    files = []
    for i, (image, erp) in enumerate(zip(images, sample["is_erp"][~sample["is_source"]])):
        path = args.output / (f"pano_{i:03}.png" if erp else f"view_{i:03}.png")
        Image.fromarray(image).save(path)
        files.append(path.resolve())
    return files


def load_cameras(path):
    """Associate generated frames with their poses and the unchanged memory slots."""
    if not path.is_file():
        return None, {}
    data = json.loads(path.read_text())
    keep = {int(i): View.parse(v, path.parent) for i, v in data.get("retained", {}).items()}
    return Scene.parse(data, path.parent), keep


def save_predictions(args, files, scene, keep):
    if len(scene.targets) != len(files):
        raise ValueError("Target count differs from the prepared camera file")
    targets = [replace(v, image=f) for v, f in zip(scene.targets, files)]
    for index, view in sorted(keep.items()):
        targets.insert(index, view)
    if args.mode == "memory":
        Scene(scene.observations, targets, scene.caption if args.prompt is None else args.prompt).save(
            args.output / "memory.json"
        )
    views = Scene(targets, [])
    views.save(args.output / "predictions.json")
    return views
