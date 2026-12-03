"""A clean joint predictor and deterministic DDIM with observation guidance."""

import math

import torch
from torch import nn


class JointDenoiser(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(121, width, 1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=3, dilation=3), nn.SiLU(),
            nn.Conv2d(width, 24, 3, padding=2, dilation=2), nn.SiLU(),
        )
        self.history = nn.Conv2d(24, 40, 1)
        self.residual = nn.Conv2d(24, 40, 1)

    def forward(self, observed_s, residual_s, base, diffusion_time):
        # Fold channel and physical time together. The first layer mixes all 40 frames.
        time = diffusion_time.reshape(-1, 1, 1, 1).expand(len(base), 1, *base.shape[-2:])
        features = self.mix(torch.cat([observed_s.flatten(1, 2), residual_s.flatten(1, 2),
                                       base.flatten(1, 2), time], dim=1))
        return self.history(features).reshape_as(base), self.residual(features).reshape_as(base)


def coefficients(diffusion_time):
    # Restrict terminal amplitude to a small positive value, with alpha_bar = signal².
    angle = diffusion_time.reshape(-1, 1, 1, 1, 1) * math.acos(0.01)
    return angle.cos(), angle.sin()


def noise_state(clean, noise, signal, sigma):
    return signal * clean + sigma * noise


def per_case_mse(value):
    return value.square().flatten(1).mean(1)


def rms_map(value):
    return per_case_mse(value).sqrt().view(-1, 1, 1, 1, 1)


def observed_error(estimate, target, hidden):
    if hidden is None:
        return per_case_mse(estimate - target)
    return per_case_mse((estimate - target) * hidden) * 4


def interleaved_mask(phases):
    frames = torch.arange(20, device=phases.device)
    return (frames % 4 == phases[:, None]).view(-1, 1, 20, 1, 1)


def times(count):
    if count < 2:
        raise ValueError('DDIM requires at least two steps')
    # Final clean estimate at the last positive diffusion time.
    return [1. - index / count for index in range(count)]


def sample(model, observed, base, noise_h, noise_r, count, gain=0., *,
           inspect=None, guide_band=None, hidden=None):
    """Sample normalized residuals and return the unmodified last history estimate.

    Observations are re-noised at the current level before every model call, using
    the same history noise along the path. Only the mutable future state is guided.
    The optional observer records an unguided trajectory and has no effect on it.
    """
    if gain < 0 or (inspect is not None and gain != 0):
        raise ValueError('Expected a nonnegative gain and diagnostics on an unguided path')
    residual_s = noise_r
    schedule = times(count)
    for index, step in enumerate(schedule):
        time = base.new_full((len(base),), step)
        signal, sigma = coefficients(time)
        observed_s = noise_state(observed, noise_h, signal, sigma)
        if hidden is not None:
            observed_s = observed_s.masked_fill(hidden, 0.)
        last = index == count - 1
        guided = gain > 0 and not last and (guide_band is None or guide_band[0] <= step <= guide_band[1])
        if guided or inspect is not None:
            with torch.enable_grad():
                variable = residual_s.detach().requires_grad_()
                history, residual = model(observed_s, variable, base, time)
                error_h = observed_error(history, observed, hidden)
                gradient = torch.autograd.grad(error_h.sum(), variable,
                                               retain_graph=inspect is not None)[0]
                if inspect is not None:
                    inspect(index, step, observed_s, variable, time, history, residual, gradient)
            history, residual = history.detach(), residual.detach()
        else:
            with torch.no_grad():
                history, residual = model(observed_s, residual_s, base, time)
        if last:
            return residual, history

        next_time = base.new_full((len(base),), schedule[index + 1])
        next_signal, next_sigma = coefficients(next_time)
        estimated_noise = (residual_s - signal * residual) / sigma
        residual_s = next_signal * residual + next_sigma * estimated_noise
        if guided:
            # A bounded state-space step, applied after the unguided DDIM proposal.
            direction = gradient / rms_map(gradient).clamp_min(1e-9)
            residual_s = residual_s - gain * (sigma - next_sigma) * direction
