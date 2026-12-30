"""Fine-tune a paper model on a JSON or JSONL manifest, with one scene per rank."""

import argparse
from pathlib import Path

from genfusion360.reconstruction.checkpoint import GLOBAL3DGS

ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "gaussians", "generator"))
    parser.add_argument(
        "--data", type=Path, required=True, help="Scene JSON, JSONL manifest or directory of JSON files"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to configs/<stage>.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--global3dgs", type=Path, help="Global 3DGS checkpoint (default under --weights)")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--init", type=Path, help="Fine-tune this model instead of the released weights")
    start.add_argument("--fresh", action="store_true", help="Initialize a fresh Gaussian head or Wan adapter")
    start.add_argument(
        "--resume", type=Path, help="Continue from a local latest.pt, restoring optimizer and EMA"
    )
    parser.add_argument("--steps", type=int, help="Stop at this absolute optimizer step")
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--accumulate", type=int, help="Microbatches per optimizer step")
    parser.add_argument("--side", type=int, help="Reconstruction input size, multiple of 28")
    parser.add_argument("--anchors", type=int, help="Gaussian anchor budget for training or guidance")
    parser.add_argument("--geometry", type=Path, help="Frozen geometry for gaussians or generator")
    parser.add_argument("--gaussians", type=Path, help="Frozen Gaussian head for generator")
    parser.add_argument("--height", type=int, help="Generation target height, multiple of 16")
    parser.add_argument("--wan", type=Path, help="Wan2.1-I2V-14B-480P folder (default under --weights)")
    parser.add_argument("--tokenizer", type=Path, help="Local UMT5 tokenizer folder for nonempty captions")
    parser.add_argument(
        "--offload",
        type=int,
        nargs="?",
        const=40,
        default=0,
        help="Stage frozen DiT blocks from CPU with checkpointed single-GPU training",
    )
    args = parser.parse_args()
    if args.stage == "geometry" and args.fresh:
        parser.error("Geometry fine-tuning starts from the released weights or a compatible --init")
    if args.stage != "generator" and (
        args.height is not None or args.offload or args.gaussians or args.wan or args.tokenizer
    ):
        parser.error("--height, --offload, --wan, --tokenizer and --gaussians apply to generator training")
    if args.stage == "geometry" and (args.anchors is not None or args.geometry):
        parser.error("Use --init for geometry weights. Geometry has no anchor budget.")
    if args.side is not None and (args.side < 56 or args.side % 28):
        parser.error("--side must be a multiple of 28 and at least 56")
    if args.anchors is not None and args.anchors < 16:
        parser.error("--anchors must be at least 16")
    if args.height is not None and (args.height < 32 or args.height % 16):
        parser.error("--height must be a multiple of 16 and at least 32")
    if not 0 <= args.offload <= 40:
        parser.error("--offload must be between 0 and 40")
    args.global3dgs = args.global3dgs or args.weights / GLOBAL3DGS
    args.init = args.init or (
        args.weights / "generator.safetensors" if args.stage == "generator" else args.global3dgs
    )
    args.geometry = args.geometry or args.global3dgs
    args.gaussians = args.gaussians or args.global3dgs
    args.wan = args.wan or args.weights / "Wan2.1-I2V-14B-480P"
    if args.resume:
        if args.config:
            parser.error(
                "A resume checkpoint already contains the run configuration. Use --init for a new run."
            )
        import torch

        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if state["stage"] != args.stage:
            parser.error(f"The specified checkpoint is for {state['stage']}")
        cfg = state["config"]
        start = state["step"]
        del state
    else:
        import yaml

        cfg = yaml.safe_load((args.config or ROOT / "configs" / f"{args.stage}.yaml").read_text())
        start = 0
    for key in ("steps", "save_every", "accumulate"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
        if cfg[key] < 1:
            parser.error(f"{key} must be positive")
    if args.stage != "generator" and args.side:
        cfg["data"]["side"] = args.side
    if args.stage == "gaussians" and args.anchors:
        cfg["model"]["anchor_budget"] = args.anchors
    if args.stage == "generator":
        if args.height is not None:
            cfg["data"]["height"] = args.height
        for key, default in (("side", 504), ("anchors", 131072)):
            cfg["render"][key] = getattr(args, key) or cfg["render"].get(key, default)
        if args.offload and not cfg["gradient_checkpointing"]:
            parser.error("Training with --offload requires gradient checkpointing")
    if start >= cfg["steps"]:
        parser.error(f"Run already at step {start}. Specify a larger --steps value to continue.")
    return args, cfg


if __name__ == "__main__":
    args, cfg = parse_args()
    from genfusion360.training.engine import launch

    launch(args, cfg)
