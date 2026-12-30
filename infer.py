"""GenFusion360 inference from images, calibrated scene files, or saved conditions."""

import argparse
import gc
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, description in [
        ("run", "Reconstruct sources, generate targets and export their joint scene.ply"),
        ("reconstruct", "Export scene.ply directly from the observations"),
        ("prepare", "Save condition.npz, cameras and guidance images"),
        ("generate", "Generate from a prepared condition.npz"),
    ]:
        p = commands.add_parser(command, help=description, description=description)
        p.add_argument(
            "input",
            type=Path,
            help="condition.npz" if command == "generate" else "Image folder or scene.json",
        )
        p.add_argument("-o", "--output", type=Path, required=True)
        p.add_argument(
            "--weights",
            type=Path,
            default=ROOT / "checkpoints",
            help="Model directory (default checkpoints/)",
        )
        p.add_argument("--device", default="cuda")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument(
            "--mode",
            choices=["memory", "sparse", "trajectory"],
            default=None if command == "generate" else "memory",
            help="Default from condition.npz" if command == "generate" else "Default memory",
        )
        if command != "generate":
            p.add_argument("--erp", action="store_true", help="Read the input folder as 2:1 panoramas")
            p.add_argument("--side", type=int, default=504, help="Geometry input side, multiple of 28")
            p.add_argument("--anchors", type=int, help="Override the protocol's anchor budget")
            p.add_argument("--global3dgs", type=Path, help="Global 3DGS checkpoint (default under --weights)")
            p.add_argument("--geometry", type=Path, help="Override the geometry component")
            p.add_argument("--gaussians", type=Path, help="Override the Gaussian head")
        if command in {"prepare", "run"}:
            p.add_argument("--height", type=int, default=480, help="Target height. Width is twice this value")
            p.add_argument(
                "--views", type=int, default=2, help="Number of automatic targets if no poses are specified"
            )
            p.add_argument("--memory", type=Path, help="Previous output directory for an update or expansion")
            p.add_argument(
                "--select", type=int, nargs="+", help="Zero-based panorama IDs to revise (default all)"
            )
        if command != "reconstruct":
            p.add_argument("--prompt", help="Override the scene caption")
        if command in {"generate", "run"}:
            p.add_argument(
                "--model",
                choices=["14b", "5b"],
                default="14b",
                help="Paper 14B generator or full 5B generator (30k EMA)",
            )
            p.add_argument(
                "--wan",
                type=Path,
                help="Wan folder containing the matching VAE and, for 14B, backbone shards",
            )
            p.add_argument("--tokenizer", type=Path, help="Local UMT5 tokenizer folder for nonempty captions")
            p.add_argument("--adapter", type=Path, help="Custom 14B adapter in safetensors format")
            p.add_argument(
                "--offload",
                type=int,
                nargs="?",
                const=None,
                default=0,
                metavar="BLOCKS",
                help="Keep DiT blocks on CPU between evaluations (all if no count is given)",
            )
            p.add_argument("--steps", type=int, default=50, help="Denoising steps (default 50)")
            p.add_argument("--cfg", type=float, default=2.0, help="Guidance scale (default 2)")
    args = parser.parse_args()
    if args.command in {"run", "generate"}:
        small = args.model == "5b"
        args.wan = args.wan or args.weights / ("Wan2.2-TI2V-5B" if small else "Wan2.1-I2V-14B-480P")
        blocks = 30 if small else 40
        if args.offload is None:
            args.offload = blocks
        if not 0 <= args.offload <= blocks:
            parser.error(f"--offload must be between 0 and {blocks}")
        if small:
            if args.adapter is not None:
                parser.error("--adapter is for 14B. Use --weights with generator-5b.safetensors for 5B.")
            if getattr(args, "height", 480) % 32:
                parser.error("5B requires --height to be a multiple of 32")
        if args.steps < 1:
            parser.error("Use a positive step count")
    if getattr(args, "side", 504) < 56 or getattr(args, "side", 504) % 28:
        parser.error("--side must be a multiple of 28 and at least 56")
    if args.command != "generate" and args.anchors is not None and args.anchors < 16:
        parser.error("--anchors must be at least 16")
    if getattr(args, "height", 480) < 32 or getattr(args, "height", 480) % 16:
        parser.error("--height must be a multiple of 16 and at least 32")
    if getattr(args, "views", 1) < 1:
        parser.error("--views must be positive")
    if getattr(args, "memory", None) is not None:
        if args.mode != "memory" or args.memory.resolve() == args.output.resolve():
            parser.error("Use --memory in memory mode with a different output folder for each round")
    elif getattr(args, "select", None) is not None:
        parser.error("--select requires --memory")
    return args


def release_memory():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(args):
    import torch

    from genfusion360.generation.views import load_condition
    from genfusion360.pipeline import (
        generate,
        load_cameras,
        prepare,
        reconstruct,
        save_predictions,
    )
    from genfusion360.scene import Scene

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for small reconstruction tests.")
        if ":" in args.device:
            torch.cuda.set_device(torch.device(args.device))
    elif args.command in ("run", "prepare"):
        raise ValueError("Rendering conditions requires CUDA and gsplat")
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "generate":
        sample = load_condition(args.input)
        args.mode = args.mode or sample["mode"]
        scene, keep = load_cameras(args.input.with_name("cameras.json"))
    torch.backends.cuda.matmul.allow_tf32 = args.mode != "trajectory"
    torch.backends.cudnn.allow_tf32 = args.mode != "trajectory"
    if args.command == "reconstruct":
        reconstruct(args, Scene.load(args.input, erp=args.erp))
        return
    if args.command != "generate":
        sample, scene, keep = prepare(args)
        if args.command == "prepare":
            return
        release_memory()
    files = generate(args, sample)
    print(f"Wrote {len(files)} generated views to {args.output}")
    if scene is not None:
        views = save_predictions(args, files, scene, keep)
        if args.command == "run":
            release_memory()
            reconstruct(args, views)


if __name__ == "__main__":
    main(parse_args())
