"""Learn one local state transition for observed innovations and issued forecasts."""

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("signed", "motion", "absolute", "shifted")
ANCHORS = ("strong_history", "ordinary")


def steps_from(value, last):
    return value - torch.cat((last, value[:, :, :-1]), dim=2)


class InnovationForecast(nn.Module):
    def __init__(self, mode, scale, width=12, persistent=False):
        super().__init__()
        self.mode = mode
        self.scale = scale
        self.persistent = persistent
        self.measurement = nn.Conv2d(2, width, 5, stride=2, padding=2)
        self.feedback = nn.Conv2d(2, width, 3, stride=2, padding=1)
        self.issued = nn.Conv2d(14, width, 5, stride=2, padding=2)
        self.transition = nn.Conv2d(3 * width, 2 * width, 1)
        self.one_step = nn.Sequential(nn.Conv2d(2 * width, width, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(width, 8, 1))
        self.correction = nn.Sequential(nn.Conv2d(2 * width, width, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(width, 8, 1))
        for branch in (self.one_step, self.correction):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def update(self, state, current, innovation):
        candidate, retention = self.transition(torch.cat((state, current, innovation), dim=1)).chunk(2, 1)
        return torch.lerp(candidate.tanh(), state, retention.sigmoid())

    def encode_series(self, layer, field):
        b, _, t, _, _ = field.shape
        code = layer(field.transpose(1, 2).reshape(b * t, *field.shape[1:2], *field.shape[-2:]))
        return F.silu(code).unflatten(0, (b, t))

    def velocity(self, decoder, state, feature):
        return F.pixel_shuffle(decoder(torch.cat((state, feature), dim=1)), 2).float() * self.scale

    def observe(self, x):
        frames = x.unbind(2)
        features = self.encode_series(self.measurement, (x / self.scale).asinh()).unbind(1)
        state = features[0].tanh()
        inferred = []
        for index in range(1, len(frames)):
            previous, observed = frames[index - 1], frames[index]
            prior = previous + self.velocity(self.one_step, state, features[index - 1])
            inferred.append(prior)
            innovation = observed - prior
            if self.mode == "motion":
                innovation = observed - previous
            elif self.mode == "absolute":
                innovation = innovation.abs()
            elif self.mode == "shifted":
                innovation = innovation.roll((8, 16), dims=(-2, -1))
            code = F.silu(self.feedback((innovation / self.scale).asinh()))
            state = self.update(state, features[index], code)
        return torch.stack(inferred, dim=2), state

    def forecast(self, state, last, h, combo, q, anchors=ANCHORS):
        base = {"strong_history": h, "ordinary": combo}
        alternative = {"strong_history": combo, "ordinary": h}
        selected = torch.cat([base[value] for value in anchors], 0)
        other = torch.cat([alternative[value] for value in anchors], 0)
        native = torch.cat([q] * len(anchors))
        origin = torch.cat([last] * len(anchors))
        phase = torch.linspace(.05, 1., q.shape[2], device=q.device)[None, None, :, None, None]
        temporal = phase.expand(len(selected), 1, q.shape[2], *q.shape[-2:])
        tag = torch.cat([q.new_full((len(q), 1, q.shape[2], *q.shape[-2:]),
                                   ANCHORS.index(value)) for value in anchors])
        terms = (native - selected, other - selected, selected - origin, native - origin,
                 steps_from(selected, origin), steps_from(native, origin))
        physical = torch.cat((*(v.div(self.scale).asinh() for v in terms), temporal, tag), 1)
        cues = self.encode_series(self.issued, physical)
        discrepancy = self.encode_series(self.feedback, ((native - selected) / self.scale).asinh())
        state = torch.cat([state] * len(anchors), 0)
        initial = state
        out = []
        for frame, feature, native_signal in zip(selected.unbind(2), cues.unbind(1), discrepancy.unbind(1)):
            signal = native_signal + initial if self.persistent else native_signal
            state = self.update(state, feature, signal)
            out.append(frame + self.velocity(self.correction, state, feature))
        forecasts = torch.stack(out, dim=2).split(len(q), dim=0)
        return dict(zip(anchors, forecasts)), state

    def forward(self, x, h, combo, q, anchors=ANCHORS):
        obs, state = self.observe(x)
        future, final = self.forecast(state, x[:, :, -1:], h, combo, q, anchors)
        return future, obs, state, final
