"""Stage-specific model initialization and objectives. Only one module is optimized."""

from collections import defaultdict

import torch

from genfusion360.generation.views import pack_views
from genfusion360.reconstruction.dvlt.model import DVLTModel
from genfusion360.reconstruction.dvlt.priors import augment_depth_prior
from genfusion360.reconstruction.head import GaussianHead
from genfusion360.reconstruction.model import (
    Reconstructor,
    autocast,
    frozen_geometry,
    load_geometry,
    load_head,
)
from genfusion360.reconstruction.render import render_condition

from .data import reconstruction_batch
from .geometry_loss import GeometryLoss
from .losses import GaussianLoss, flow_loss


class Geometry:
    def __init__(self, args, cfg, sampler, device):
        self.cfg, self.device = cfg, device
        self.net = (
            DVLTModel().to(device) if args.resume else load_geometry(args.init, device, decode_chunk_size=128)
        ).train()
        if device.type == "cpu" and torch.distributed.is_initialized():
            # CPU convolution returns different strides for pinhole and ERP inputs.
            # Restore the singleton axes of this 1x1 gradient to DDP's bucket layout.
            weight = self.net.depth_decoder.output_block[-1].weight
            weight.register_hook(lambda grad: grad.flatten(1).view_as(grad))
        if cfg["gradient_checkpointing"]:
            self.net.enable_gradient_checkpointing()
        self.loss = GeometryLoss(cfg["loss"]).to(device)

    def groups(self):
        opt = self.cfg["optimizer"]
        groups = defaultdict(list)
        for name, param in self.net.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("patch_embed_encoder."):
                key = "patch_embed"
            elif name.startswith("recurrent_blocks."):
                key = "recurrent_blocks"
            elif name.startswith(
                ("pose_embed.", "intr_embed.", "depth_embed.", "pose_null_token", "intr_null_token")
            ):
                key = "cond_embed"
            else:
                key = "heads"
            wd = opt["weight_decay"] if param.ndim > 1 and not name.endswith(".bias") else 0.0
            groups[(key, wd)].append(param)
        return [
            dict(params=ps, lr=opt["lr"] * opt["multipliers"].get(k, 1.0), weight_decay=wd)
            for (k, wd), ps in groups.items()
        ]

    def __call__(self, model, scene, step, rng):
        batch = reconstruction_batch(scene, "geometry", self.cfg["data"]["side"], self.device)
        cfg = self.cfg["priors"]
        # Share conditioning flags and recurrence depth across ranks.
        draws = torch.rand(3, generator=torch.Generator().manual_seed(1_000_003 + step))
        flags = [int(r < p) for r, p in zip(draws, cfg["probabilities"])]
        prior = None
        if flags[1]:
            prior, _ = augment_depth_prior(
                batch["depths"],
                batch["point_masks"],
                keep_range=cfg["depth_keep"],
                noise_std=cfg["depth_noise"],
            )
        with autocast(self.device):
            pred = model(batch, step=step, cond_flags=flags, prior_depth=prior)
        return self.loss(pred, batch)


class Gaussians:
    def __init__(self, args, cfg, sampler, device):
        self.cfg, self.device = cfg, device
        self.geometry = load_geometry(
            args.geometry, device, conditioned=False, decode_chunk_size=128
        ).requires_grad_(False)
        self.net = (
            GaussianHead(**cfg["model"]).to(device)
            if args.fresh or args.resume
            else load_head(args.init, device, **cfg["model"])
        )
        self.net.train()
        self.loss = GaussianLoss(cfg).to(device)

    def groups(self):
        opt = self.cfg["optimizer"]
        return [dict(params=list(self.net.parameters()), lr=opt["lr"], weight_decay=opt["weight_decay"])]

    def __call__(self, model, scene, step, rng):
        views = reconstruction_batch(scene, "gaussians", self.cfg["data"]["side"], self.device)
        geom = frozen_geometry(self.geometry, views, len(scene.observations))
        with autocast(self.device):
            pred = model(views, geom, render=True)
        return self.loss(pred, views)


def training_caption(scene):
    """Use the middle input caption for every slot, with a scene-level override."""
    return scene.caption or scene.observations[len(scene.observations) // 2].caption


class Generator:
    def __init__(self, args, cfg, sampler, device):
        from genfusion360.generation.condition import Conditioner, load_wan_vae
        from genfusion360.generation.lora import freeze_pretrained_patch_columns
        from genfusion360.generation.model import build_mvwan
        from genfusion360.generation.text import PerViewText, encode_captions
        from genfusion360.generation.wan.flow_match import FlowMatchScheduler

        self.cfg, self.device = cfg, device
        prompts = []
        for group in sampler.groups:
            for scene, pool in group:
                if pool and not scene.caption:
                    prompts.extend(v.caption for v in scene.observations)
                else:
                    prompts.append(training_caption(scene))
        captions = encode_captions(prompts, args.wan, device, args.tokenizer)
        text = PerViewText(args.weights, device, captions, cfg["dropout"]["text"])
        vae = load_wan_vae(args.wan / "Wan2.1_VAE.pth", device)
        self.cond = Conditioner(vae, text, device)
        self.render = cfg["render"].copy()
        anchors = self.render.pop("anchors")
        self.renderer = Reconstructor(
            args.weights,
            device,
            mode="training",
            anchors=anchors,
            geometry=args.geometry,
            gaussians=args.gaussians,
        )
        self.net = build_mvwan(
            args.wan, None if args.fresh or args.resume else args.init, lora_config=cfg["lora"]
        )
        self.net.place(device, args.offload).train()
        if cfg["freeze_pretrained_patch_columns"]:
            freeze_pretrained_patch_columns(self.net)
        self.net.gradient_checkpointing = cfg["gradient_checkpointing"]
        self.flow = FlowMatchScheduler(shift=cfg["shift"], training=True)

    def groups(self):
        opt = self.cfg["optimizer"]
        return self.net.parameter_groups(opt["lr"], opt["patch_lr"], opt["weight_decay"])

    def __call__(self, model, scene, step, rng):
        from genfusion360.generation.condition import drop_conditions, frames_to_tensor

        sample = pack_views(
            scene.observations,
            scene.targets,
            height=self.cfg["data"]["height"],
            caption=training_caption(scene),
            training=True,
        )
        drops = self.cfg["dropout"]
        dropped = bool(torch.rand((), device=self.device) < drops["condition"])
        if rng.random() >= drops["render"] and not dropped:
            render_condition(self.renderer, sample, **self.render)
        latent = self.cond.encode(frames_to_tensor(sample["frames"], self.device))
        batch = self.cond.build(sample, latent, skip_content=dropped)
        if dropped:
            batch = drop_conditions(batch, self.cond.zero_latent(*sample["frames"].shape[1:3]))
        batch["target"] = (~batch["is_source"])[None]
        clean = latent[None]
        ids = torch.randint(0, self.flow.num_train_timesteps, (len(clean),))
        t = self.flow.timesteps[ids].to(clean)
        sigma = self.flow.sigmas[ids].to(clean).view(-1, 1, 1, 1, 1)
        noise = torch.randn_like(clean)
        noisy = (1.0 - sigma) * clean + sigma * noise
        context = self.cond.text.batch([sample], training=True, condition_dropped=[dropped])
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            velocity = model(
                noisy, batch["y"], batch["raymap"], batch["flag"], t, context, render=batch["render"]
            )
        loss, terms = flow_loss(velocity, noise - clean, batch, self.flow.linear_timesteps_weights[ids])
        terms["render_used"] = float(sample["render_ok"])
        return loss, terms


STAGES = {"geometry": Geometry, "gaussians": Gaussians, "generator": Generator}
