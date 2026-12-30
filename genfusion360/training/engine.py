"""Single-process and torchrun training, with portable model exports and a local resume file."""

import json
import math
import os
import random
from contextlib import nullcontext

import torch
import torch.distributed as dist
import yaml
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel

from genfusion360.reconstruction.checkpoint import GLOBAL3DGS, save_global3dgs

from .data import SceneSampler
from .ema import AdapterEMA
from .stages import STAGES


def lr_ratio(step, cfg):
    """The horizon belongs to the original schedule, independent of the requested stop step."""
    warmup, total = cfg["warmup"], cfg["total"]
    start = cfg.get("warmup_start", 0.0)
    if step < warmup:
        return start + (1.0 - start) * step / max(warmup, 1)
    if cfg["kind"] == "wsd":
        decay = cfg["decay_steps"]
        phase = max(0.0, min(1.0, (step - (total - decay)) / max(decay, 1)))
        unit = 1.0 - phase
    elif cfg["kind"] == "cosine":
        phase = min(1.0, (step - warmup) / max(total - warmup, 1))
        unit = (1 + math.cos(math.pi * phase)) / 2
    else:
        raise ValueError("Unknown learning rate schedule")
    return cfg["min_ratio"] + (1.0 - cfg["min_ratio"]) * unit


def save_checkpoint(output, stage, step, cfg, net, optim, ema, *, geometry=None):
    meta = {"stage": stage, "step": str(step)}
    if stage == "generator":
        from genfusion360.generation.lora import adapter_state

        live = adapter_state(net)
        meta.update(
            mvwan_format="lora_v1", mvwan_text_mode="per_view", lora_config=json.dumps(net.lora_config)
        )
    else:
        live = {name: value.detach().cpu().contiguous() for name, value in net.state_dict().items()}
    state = {"stage": stage, "step": step, "net": live, "optimizer": optim.state_dict(), "config": cfg}
    export = live
    suffix = ""
    if ema is not None:
        state["ema"] = ema.state_dict()
        state["ema_metadata"] = ema.metadata()
        if ema.updates and step % ema.every == 0:
            export, suffix = state["ema"], "_ema"
            meta["ema"] = json.dumps(ema.metadata())
    path = output / f"{stage}_{step:07d}{suffix}.safetensors"
    tmp = path.with_suffix(".tmp")
    save_file(export, tmp, metadata=meta)
    tmp.replace(path)
    torch.save(state, output / "latest.pt.tmp")
    (output / "latest.pt.tmp").replace(output / "latest.pt")
    print(f"Saved {path}", flush=True)
    if stage == "gaussians" and step == cfg["steps"]:
        save_global3dgs(output / GLOBAL3DGS, geometry, live, step)
        print(f"Saved {output / GLOBAL3DGS}", flush=True)


def restore(path, stage, net, optimizer, ema):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if stage != state["stage"]:
        raise ValueError(f"Expected a {stage} checkpoint, found {state['stage']}")
    if stage == "generator":
        from genfusion360.generation.lora import load_adapter

        if net.lora_config != state["config"]["lora"]:
            raise ValueError("LoRA parameters differ from the saved run")
        load_adapter(net, state["net"])
    else:
        net.load_state_dict(state["net"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if ema is not None:
        ema.load_state_dict(state["ema"], state["ema_metadata"])
    return state["step"]


def train(args, cfg, device, rank, world):
    torch.manual_seed(cfg["seed"])
    sampler = SceneSampler(args.data, args.stage, cfg["data"])
    stage = STAGES[args.stage](args, cfg, sampler, device)
    net = stage.net
    groups = stage.groups()
    rates = [g["lr"] for g in groups]
    params = [p for p in net.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(
        groups,
        betas=tuple(cfg["optimizer"]["betas"]),
        eps=cfg["optimizer"]["eps"],
        fused=device.type == "cuda",
    )
    if args.stage == "generator":
        from genfusion360.generation.lora import audit_trainable_coverage

        audit_trainable_coverage(net, optim)
    ema = AdapterEMA(net, **cfg["ema"]) if rank == 0 and args.stage == "generator" else None
    begin = restore(args.resume, args.stage, net, optim, ema) if args.resume else 0
    model = net
    if world > 1:
        model = DistributedDataParallel(
            net,
            device_ids=[device.index] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
            find_unused_parameters=args.stage == "gaussians",
        )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(
            f"Training {args.stage} on {world} ranks, {sum(p.numel() for p in params):,} trainable parameters",
            flush=True,
        )
    accumulation = cfg["accumulate"]
    for step in range(begin, cfg["steps"]):
        ratio = lr_ratio(step + int(args.stage == "gaussians"), cfg["schedule"])
        for group, base in zip(optim.param_groups, rates):
            group["lr"] = base * ratio
        optim.zero_grad(set_to_none=True)
        total = 0.0
        sums = {}
        for micro in range(accumulation):
            # Recreate data and augmentation decisions from the exact optimizer position.
            seed = cfg["seed"] + (step * accumulation + micro) * world + rank
            rng = random.Random(seed)
            torch.manual_seed(seed)
            scene = sampler.draw(rng)
            sync = model.no_sync() if world > 1 and micro + 1 < accumulation else nullcontext()
            with sync:
                loss, metrics = stage(model, scene, step, rng)
                (loss / accumulation).backward()
            total += loss.detach() / accumulation
            for key, value in metrics.items():
                scalar = torch.as_tensor(value, device=device).detach().float()
                sums[key] = sums.get(key, 0.0) + scalar / accumulation
        grad = torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"], error_if_nonfinite=True)
        optim.step()
        done = step + 1
        if ema is not None:
            ema.update(net, done)
        if world > 1:
            values = torch.stack([total, *sums.values()])
            dist.all_reduce(values)
            values /= world
            total, sums = values[0], dict(zip(sums, values[1:]))
        if rank == 0:
            fields = " ".join(f"{key}={float(value):.5g}" for key, value in sums.items())
            print(
                f"{done}/{cfg['steps']} loss={float(total):.6g} grad={float(grad):.5g} "
                f"lr={optim.param_groups[0]['lr']:.4g} {fields}",
                flush=True,
            )
        if done % cfg["save_every"] == 0 or done == cfg["steps"]:
            if rank == 0:
                save_checkpoint(args.output, args.stage, done, cfg, net, optim, ema, geometry=args.geometry)
            if world > 1:
                dist.barrier()


def launch(args, cfg):
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Training needs CUDA. Geometry also supports --device cpu.")
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", device.index or 0)))
        torch.cuda.set_device(device)
    elif args.stage != "geometry":
        raise ValueError("Gaussian rasterization for this stage requires CUDA and gsplat")
    if world > 1:
        if args.offload:
            raise ValueError("Use --offload with a single process")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, cfg, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
