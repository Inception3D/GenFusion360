# Modified for GenFusion360. See licenses/.
"""Generate target views with the shifted Euler sampler for both Wan backbones.

Source slots are re-noised to the current sigma at every step (their clean
latent is in the condition channels), so the model only ever sees source
slots at the distribution it was trained on; target slots start from noise.
"""

from __future__ import annotations

import torch

from .condition import Conditioner, drop_conditions, frames_to_tensor, tensor_to_uint8
from .wan.flow_match import FlowMatchScheduler


def sampling_noise(shape, device, seed):
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    source_noise = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    return noise, source_noise


@torch.no_grad()
def sample_targets(
    model,
    conditioner: Conditioner,
    sample: dict,
    steps=50,
    shift=5.0,
    seed=0,
    cfg_scale=2.0,
    progress_callback=None,
):
    """Denoise target slots jointly with re-noised sources at each step."""
    device = conditioner.device
    frames = frames_to_tensor(sample["frames"], device)
    latents = conditioner.encode(frames)  # [C, F, h, w]
    cond = conditioner.build(sample, latents)
    context = conditioner.text.batch([sample])
    null_context = conditioner.text.null(1, len(sample["frames"]))
    uncond = (
        drop_conditions(cond, conditioner.zero_latent(*sample["frames"].shape[1:3]))
        if cfg_scale != 1.0
        else None
    )
    is_source = cond["is_source"]
    scheduler = FlowMatchScheduler(steps, shift)
    noise, source_noise = sampling_noise(latents.shape, device, seed)
    x = noise[None].clone()
    src = is_source.view(1, 1, -1, 1, 1)
    for step_index, timestep in enumerate(scheduler.timesteps):
        sigma = scheduler.sigmas[step_index]
        renoised = ((1.0 - sigma) * latents + sigma * source_noise)[None]
        x = torch.where(src, renoised, x)
        t = timestep.view(1).to(device=device, dtype=torch.float32)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            velocity = model(x, cond["y"], cond["raymap"], cond["flag"], t, context, render=cond["render"])
            if uncond is not None:
                v_u = model(
                    x, uncond["y"], uncond["raymap"], uncond["flag"], t, null_context, render=uncond["render"]
                )
                velocity = v_u + float(cfg_scale) * (velocity - v_u)
        x = scheduler.step(step_index, velocity.float(), x)
        if progress_callback is not None:
            progress_callback(step_index + 1, len(scheduler.timesteps), float(sigma))
    target = ~is_source
    pred = conditioner.decode(x[0][:, target])
    return tensor_to_uint8(pred)
