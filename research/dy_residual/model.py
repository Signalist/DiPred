"""Deterministic residual interpolation and forecasting on physical lead times."""

from typing import NamedTuple

import torch
from torch import nn

from ..structured_residual.core import WINDOW


class TimedField(nn.Module):
    """A narrow DiPred-style spatial encoder with lead-conditioned state decoding."""

    def __init__(self):
        super().__init__()
        width, features = 22, 16
        self.context = nn.Sequential(
            nn.Conv2d(4 * WINDOW, width, 1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=3, dilation=3), nn.SiLU(),
            nn.Conv2d(width, features, 3, padding=2, dilation=2),
        )
        self.state = nn.Conv2d(2, features, 3, padding=1, bias=False)
        self.time = nn.Sequential(nn.Linear(4, features), nn.SiLU(), nn.Linear(features, 2 * features))
        self.head = nn.Sequential(nn.Conv2d(features, features, 1), nn.SiLU(), nn.Conv2d(features, 2, 1))
        nn.init.normal_(self.head[-1].weight, std=0.02)
        nn.init.zeros_(self.head[-1].bias)

    def encode(self, history, base):
        return self.context(torch.cat((history.flatten(1, 2), base.flatten(1, 2)), dim=1))

    def fields(self, context, state, leads):
        """leads is [batch, number of requested frames]; output is [B, 2, T, Y, X]."""
        t = leads.to(context.dtype) / WINDOW
        amplitude, bias = self.time(torch.stack((t, t.square(), (torch.pi * t).sin(),
                                                 (torch.pi * t).cos()), dim=-1)).chunk(2, dim=-1)
        features = (context + self.state(state)).unsqueeze(1)
        features = features * (1 + amplitude[..., None, None]) + bias[..., None, None]
        batch, count, width, ny, nx = features.shape
        return self.head(features.reshape(batch * count, width, ny, nx)).reshape(
            batch, count, 2, ny, nx).transpose(1, 2)

    def frame(self, context, state, lead):
        return self.fields(context, state, lead[:, None])[:, :, 0]


class Interpolator(TimedField):
    def frame(self, context, endpoint, lead):
        prediction = super().frame(context, endpoint, lead)
        lead = lead[:, None, None, None]
        anchored = torch.where(lead == WINDOW, endpoint, prediction)
        return torch.where(lead == 0, torch.zeros_like(endpoint), anchored)

    def at(self, context, endpoint, lead):
        if lead == 0:
            return torch.zeros_like(endpoint)
        if lead == WINDOW:
            return endpoint
        return super().frame(context, endpoint, context.new_full((len(context),), lead))

    def trajectory(self, context, endpoint):
        interior = torch.arange(1, WINDOW, device=context.device).expand(len(context), -1)
        return torch.cat((self.fields(context, endpoint, interior), endpoint.unsqueeze(2)), dim=2)


class Rollout(NamedTuple):
    states: tuple
    endpoints: tuple


class ResidualIF(nn.Module):
    def __init__(self):
        super().__init__()
        self.interpolator = Interpolator()
        self.forecaster = TimedField()

    @staticmethod
    def zero_state(base):
        return torch.zeros_like(base[:, :, 0])

    def rollout(self, contexts, state, schedule):
        """Keep every endpoint and state in the graph for full-path losses."""
        if not schedule or schedule[0] != 0 or schedule[-1] >= WINDOW:
            raise ValueError('Schedule must begin at zero and precede the horizon')
        if any(a >= b for a, b in zip(schedule, schedule[1:])):
            raise ValueError('Schedule must increase strictly')
        i_context, f_context = contexts
        states, endpoints = [], []
        for index, lead in enumerate(schedule):
            states.append(state)
            endpoint = self.forecaster.frame(f_context, state, state.new_full((len(state),), lead))
            endpoints.append(endpoint)
            if index + 1 < len(schedule):
                after = self.interpolator.at(i_context, endpoint, schedule[index + 1])
                before = self.interpolator.at(i_context, endpoint, lead)
                state = state + after - before
        return Rollout(tuple(states), tuple(endpoints))

    def encode(self, history, base):
        return self.interpolator.encode(history, base), self.forecaster.encode(history, base)

    def forward(self, history, base, schedule):
        contexts = self.encode(history, base)
        trace = self.rollout(contexts, self.zero_state(base), schedule)
        return self.interpolator.trajectory(contexts[0], trace.endpoints[-1])

    def lookahead(self, history, base, true_endpoint, lead):
        i_context, f_context = self.encode(history, base)
        state = self.interpolator.frame(i_context, true_endpoint, lead)
        first = self.forecaster.frame(f_context, state, lead)
        next_state = self.interpolator.frame(i_context, first, lead + 1)
        second = self.forecaster.frame(f_context, next_state, lead + 1)
        return first, second
