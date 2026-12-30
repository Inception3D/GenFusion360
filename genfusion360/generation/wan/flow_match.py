# Modified for GenFusion360. See licenses/DiffSynth-Apache-2.0.txt.
"""The shifted Wan flow schedule and first-order Euler sampler."""

import torch


class FlowMatchScheduler:
    num_train_timesteps = 1000

    def __init__(self, steps=50, shift=5.0, *, training=False):
        if training:
            steps = self.num_train_timesteps
        sigma = torch.linspace(1.0, 0.0, steps + 1)[:-1]
        self.sigmas = shift * sigma / (1 + (shift - 1) * sigma)
        self.timesteps = self.sigmas * self.num_train_timesteps
        if training:
            weights = torch.exp(-2 * ((self.timesteps - steps / 2) / steps) ** 2)
            weights = weights - weights.min()
            self.linear_timesteps_weights = weights * (steps / weights.sum())

    def step(self, index, velocity, sample):
        next_sigma = self.sigmas[index + 1] if index + 1 < len(self.sigmas) else 0
        return sample + velocity * (next_sigma - self.sigmas[index])
