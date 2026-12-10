"""Parameter-matched local conditioning of the existing spatial state write."""

import torch
from torch.nn import functional as F

from split_field_net import StateCorrector

ARMS = ("local_product", "local_additive", "reflected_product")


class ConditionalHead(StateCorrector):
    def forward(self, data, idx, arm):
        if arm not in ARMS:
            raise ValueError(f"Unknown state write: {arm}")
        current = self.encoder(data.native[idx])
        summary = self.summary(current)
        initial = self.observed(data.initial[idx])
        context = initial.flip((-2, -1)) if arm == "reflected_product" else initial
        context = context.unsqueeze(2)
        write_summary = summary + context if arm == "local_additive" else summary * (1 + context)
        state = self.dynamics(current, write_summary, initial, "one", "natural")
        v = self.decoder(torch.cat((current, summary, state), dim=1))
        n, c, t, h, w = v.shape
        pixels = F.pixel_shuffle(v.transpose(1, 2).reshape(n*t, c, h, w), 4)
        increment = pixels.reshape(n, t, 2, h*4, w*4).transpose(1, 2)*data.scale[idx]
        return data.centre[idx]+increment, increment, state
